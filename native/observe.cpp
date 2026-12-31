// One trace per isolated worker. The ordinary editor and evaluation bridge
// has no observer, scheduler changes or trace dependencies.
#include "llama.h"
#include <cmath>
#include <limits>
#include <string_view>
#include <unordered_map>

static bool observe(ggml_tensor *, bool, void *);
static bool unfused_replay=false;
static llama_context *observed_context(llama_model *model, llama_context_params cp) {
    cp.cb_eval = observe;
    if(unfused_replay) cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_init_from_model(model, cp);
}
#define llama_init_from_model observed_context
#include "runtime.cpp"
#undef llama_init_from_model

#include "schedule.inc"

namespace {
struct Reading {
    ggml_tensor *residual = nullptr, *ids = nullptr, *weights = nullptr;
};
struct Observation {
    State *state = nullptr;
    float *output = nullptr;
    float *detail = nullptr;
    int focus = -1;
    int rows = 0, streams = 0, top = 0, coordinate = 0;
    bool duplicate = false, tail_only = false;
    std::vector<Reading> layers;
    std::vector<float> x;
    std::vector<uint16_t> half;

    float *cell(int position, int layer) const {
        return output + (size_t(position) * state->depth + layer) * (4*streams + 2*top);
    }

    // Only the last token requests logits. Several backends prune earlier
    // positions before the last residual, or at the boundary of shared KV.
    bool has_rows(int64_t n) const { return n == rows || n == 1; }

    void hidden(int layer) {
        auto *t = layers[layer].residual;
        int d = state->width, axis = streams > 1 ? 2 : 1;
        if (!t || !t->buffer || !t->data || t->ne[0] != d || !has_rows(t->ne[axis]) ||
            t->ne[3] != 1 || (axis == 1 ? t->ne[2] != 1 : t->ne[1] != streams) ||
            (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) ||
            t->nb[0] != ggml_type_size(t->type)) return;
        int n = int(t->ne[axis]);
        for (int p = tail_only ? n-1 : 0; p < n; ++p) {
            for (int j = 0; j < streams; ++j) {
                size_t offset = p*t->nb[axis] + j*t->nb[1];
                if (offset + d*t->nb[0] > ggml_nbytes(t)) return;
                if (t->type == GGML_TYPE_F32) {
                    ggml_backend_tensor_get(t, x.data(), offset, d*sizeof(float));
                } else {
                    auto convert = ggml_get_type_traits(t->type)->to_float;
                    if (!convert) return;
                    ggml_backend_tensor_get(t, half.data(), offset, d*sizeof(uint16_t));
                    convert(half.data(), x.data(), d);
                }
                if (detail && layer == focus) {
                    const auto row = size_t(rows-n+p)*streams + j;
                    std::copy_n(x.data(), d, detail + row*d);
                }
                double sum = 0;
                int peak = 0;
                for (int k = 0; k < d; ++k) {
                    sum += double(x[k])*x[k];
                    if (std::abs(x[k]) > std::abs(x[peak])) peak = k;
                }
                float *dst = cell(rows-n+p, layer) + 4*j;
                dst[0] = float(std::sqrt(sum/d));
                dst[1] = x[coordinate];
                dst[2] = x[peak];
                dst[3] = float(peak);
            }
        }
    }

    void routes(int layer) {
        auto *ids = layers[layer].ids, *w = layers[layer].weights;
        if (!top || !ids || !w || !ids->data || !w->data || !ids->buffer || !w->buffer ||
            ids->type != GGML_TYPE_I32 || w->type != GGML_TYPE_F32 ||
            ids->ne[1] != w->ne[1] || !has_rows(w->ne[1]) ||
            !ids->view_src || ids->view_src->op != GGML_OP_ARGSORT) return;
        for (auto *t : {ids, w}) {
            if (t->ne[0] != top || t->ne[2] != 1 || t->ne[3] != 1 ||
                t->nb[0] != 4 || t->nb[1] < size_t(top)*4) return;
        }
        int32_t tmp[128];
        int n = int(w->ne[1]);
        for (int p = tail_only ? n-1 : 0; p < n; ++p) {
            float *dst = cell(rows-n+p, layer) + 4*streams;
            ggml_backend_tensor_get(ids, tmp, p*ids->nb[1], top*sizeof(int32_t));
            for (int k = 0; k < top; ++k) dst[k] = float(tmp[k]);
            ggml_backend_tensor_get(w, dst+top, p*w->nb[1], top*sizeof(float));
        }
    }
};
Observation sample;

int indexed(std::string_view name, std::string_view &part) {
    auto split = name.rfind('-');
    if (split == name.npos || split+1 >= name.size()) return -1;
    part = name.substr(0,split);
    int index = 0;
    for (char c : name.substr(split+1)) {
        if (c < '0' || c > '9' || index > 2048) return -1;
        index = 10*index + (c-'0');
    }
    return index;
}
}

#include "heads.inc"

static bool observe(ggml_tensor *t, bool ask, void *data) {
    if(weights.out && data==weights.state) {
        std::string_view op;
        if(indexed(t->name,op)==weights.layer && op=="kq_soft_max") {
            if(!ask)weights.read(t);
            return true;
        }
        return !ask;
    }
    if (!sample.output || data != sample.state) return false;
    graph_tap(t, ask);
#ifndef AXON_RETAIN
    // Do not split the fused router by requesting the top-k operation.
    // Wait for the reshape that consumes the completed normalized weights.
    if (sample.top && t->op == GGML_OP_RESHAPE && t->src[0]) {
        std::string_view op;
        int i = indexed(t->src[0]->name,op);
        if (i>=0 && i < sample.state->depth && op=="ffn_moe_weights_norm" &&
            t->src[0]==sample.layers[i].weights) {
            if (!ask) sample.routes(i);
            return true;
        }
    }
#endif
    std::string_view op;
    int layer = indexed(t->name,op);
    if (layer < 0 || layer >= sample.state->depth) return !ask;
    if(heads.out && heads.counts[layer] && (op=="kqv_out" || op=="attn_pregate")) {
        if(!ask) heads.read(t,layer,op=="kqv_out" ? 1:2);
        return true;
    }
    auto &r = sample.layers[layer];
    auto record = [&](ggml_tensor *&target) {
        if (target) sample.duplicate = true;
        target = t;
    };
    if (ask && sample.top) {
        if (op == "ffn_moe_topk") record(r.ids);
        if (op == "ffn_moe_weights_norm") record(r.weights);
    }
    if (op == (sample.streams>1 ? "l_last" : "l_out")) {
        if (ask) record(r.residual);
#ifndef AXON_RETAIN
        if (!ask) sample.hidden(layer);
        return true;
#endif
    }
    return !ask;
}

extern "C" int ax_watch(State *s, float *out, size_t count, int rows, int streams, int k, int coordinate) {
    if (!s || !out || rows<1 || rows>512 || s->depth<1 || s->depth>2048 ||
        streams<1 || streams>32 || k<0 || k>128 || coordinate<0 || coordinate>=s->width ||
        count!=size_t(rows)*s->depth*(4*streams+2*k)) return -1;
    sample.state = s;
    sample.rows = rows;
    sample.streams = streams;
    sample.top = k;
    sample.coordinate = coordinate;
    sample.duplicate = false;
    sample.tail_only = false;
    sample.layers.assign(s->depth, Reading{});
    sample.x.resize(s->width);
    sample.half.resize(s->width);
    heads.out=nullptr;
    heads.info=nullptr;
    sample.output = out;
    sample.detail = nullptr;
    sample.focus = -1;
    std::fill_n(out, count, std::numeric_limits<float>::quiet_NaN());
    return 0;
}
// Chat only samples the output position. Never substitute it for another row.
extern "C" int ax_tail(State *s) {
    if (s != sample.state || !sample.output) return -1;
    sample.tail_only = true;
    return 0;
}
// Optional, caller-owned [position, residual stream, channel] buffer.
// Reuse the already-read vector. No new graph changes or device transfers.
extern "C" int ax_focus(State *s, float *out, size_t count, int layer) {
    if (!s || s!=sample.state || !sample.output || !out || layer<0 || layer>=s->depth ||
        count!=size_t(sample.rows)*sample.streams*s->width) return -1;
    sample.detail = out;
    sample.focus = layer;
    std::fill_n(out, count, std::numeric_limits<float>::quiet_NaN());
    return 0;
}
extern "C" int ax_read(State *s) {
    if (!sample.output || s != sample.state) return -1;
#ifdef AXON_RETAIN
    for (int i = 0; i < s->depth; ++i) {
        sample.hidden(i);
        sample.routes(i);
    }
#endif
    sample.detail = nullptr;
    heads.out=nullptr;
    heads.info=nullptr;
    sample.output = nullptr;
    return sample.duplicate ? -2 : 0;
}
extern "C" int ax_piece(State *s, int token, char *out, int size) {
    return llama_token_to_piece(s->vocab,token,out,size,0,true);
}
