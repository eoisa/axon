// Small, synchronous C ABI over the pinned llama.cpp API. Each job owns a process.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
struct State {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_batch_ext *batch = nullptr;
    llama_adapter_lora *adapter = nullptr;
    const llama_vocab *vocab = nullptr;
    float *activations = nullptr;
    float *attention = nullptr;
    int width = 0, depth = 0, next = 0;
    int site = 0;
    std::vector<uint8_t> seen;
    ~State() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model); // owns any remaining adapter
    }
};

bool capture(ggml_tensor *t, bool ask, void *data) {
    auto *s = static_cast<State *>(data);
    if (!s->activations) return false;
    int layer = -1;
    char extra;
    static const char *names[] = {"l_out-%d%c", "ffn_out-%d%c", "hc_mixed-%d%c",
                                  "hc_mixed-%d%c", "l_last-%d%c"};
    if (std::sscanf(t->name, names[s->site], &layer, &extra) != 1 ||
        layer < 0 || layer >= s->depth || t->ne[0] != s->width || t->ne[1] < 1 ||
        t->ne[2] < 1 || t->ne[3] != 1 || (s->site != 4 && t->ne[2] != 1) ||
        (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16) ||
        t->nb[0] != ggml_type_size(t->type)) return false;
    // Two learned mixers per block. The second feeds its FFN. The first in
    // the following block reads the completed attention + FFN residual.
    if (s->site == 3 && (layer == 0 || s->seen[layer])) return false;
    if (!ask) {
        auto *dst_base = s->attention && !s->seen[layer] ? s->attention : s->activations;
        s->seen[layer] = 1;
        int target = s->site == 3 ? layer - 1 : layer;
        float *dst = dst_base + size_t(target) * s->width;
        int axis = s->site == 4 ? 2 : 1;
        size_t off = (t->ne[axis] - 1) * t->nb[axis];
        int streams = s->site == 4 ? int(t->ne[1]) : 1;
        if (streams == 1 && t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, dst, off, sizeof(float) * s->width);
        } else {
            std::vector<float> tmp(s->width);
            std::vector<uint16_t> half(s->width);
            std::fill_n(dst, s->width, 0.f);
            for (int i = 0; i < streams; ++i) {
                if (t->type == GGML_TYPE_F32)
                    ggml_backend_tensor_get(t, tmp.data(), off, sizeof(float) * s->width);
                else {
                    ggml_backend_tensor_get(t, half.data(), off, sizeof(uint16_t) * s->width);
                    ggml_get_type_traits(t->type)->to_float(half.data(), tmp.data(), s->width);
                }
                for (int j = 0; j < s->width; ++j) dst[j] += tmp[j] / streams;
                off += t->nb[1];
            }
        }
    }
    return true;
}

void quiet(ggml_log_level level, const char *msg, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) std::fputs(msg, stderr);
}
}

static std::vector<ggml_backend_dev_t> cuda_devices() {
    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto reg = ggml_backend_dev_backend_reg(dev);
        if (reg && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0)
            devices.push_back(dev);
    }
    return devices;
}

extern "C" {
// Linux release archives contain multiple CPU variants as dynamic modules.
// Look beside the verified runtime, not beside the Python executable.
int ax_runtime(const char *directory) {
    try {
        static std::once_flag init;
        std::call_once(init, [directory] {
            llama_log_set(quiet, nullptr);
#ifdef __linux__
            if (directory && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))
                ggml_backend_load_all_from_path(directory);
#endif
            llama_backend_init();
        });
        int flags = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) ? 1 : 0;
        if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) ||
            ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU))
            flags |= 2;
        if (!cuda_devices().empty()) flags |= 4;
        return flags;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 0;
    }
}

State *ax_open(const char *path, int gpu, int ffn, int *dims) {
    try {
        if (!(ax_runtime(nullptr) & 1)) return nullptr;
        auto s = std::make_unique<State>();
        auto mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
        mp.use_extra_bufts = false;
        std::vector<ggml_backend_dev_t> devices;
        if (gpu == 2) {
            devices = cuda_devices();
            if (devices.empty()) return nullptr;
            devices.push_back(nullptr);
            mp.devices = devices.data();
        }
        mp.n_gpu_layers = gpu ? 999 : 0;
        s->model = llama_model_load_from_file(path, mp);
        if (!s->model) return nullptr;
        s->depth = llama_model_n_layer(s->model);
        s->width = llama_model_n_embd(s->model);
        s->vocab = llama_model_get_vocab(s->model);
        s->site = ffn ? 1 : 0;
        s->seen.resize(s->depth);
        auto cp = llama_context_default_params();
        cp.n_ctx = std::min(2048, llama_model_n_ctx_train(s->model));
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = std::clamp(int(std::thread::hardware_concurrency()/2), 1, 10);
        cp.cb_eval = capture;
        cp.cb_eval_user_data = s.get();
        s->ctx = llama_init_from_model(s->model, cp);
        if (!s->ctx) return nullptr;
        s->batch = llama_batch_ext_init(s->ctx);
        if (!s->batch) return nullptr;
        dims[0] = s->depth;
        dims[1] = s->width;
        dims[2] = llama_vocab_n_tokens(s->vocab);
        dims[3] = cp.n_ctx;
        return s.release();
    } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return nullptr; }
}

void ax_close(State *s) { delete s; }
int ax_site(State *s, int site) {
    if (site < 0 || site > 4) return -1;
    s->site = site;
    return 0;
}

int ax_prompt(State *s, const char *input, char *out, int size) {
    auto tmpl = llama_model_chat_template(s->model, nullptr);
    if (!tmpl) return -1;
    llama_chat_message msg{"user", input};
    return llama_chat_apply_template(tmpl, &msg, 1, true, out, size);
}

int ax_encode(State *s, const char *text, int len, int *ids, int size, int special) {
    return llama_tokenize(s->vocab, text, len, ids, size, special, special);
}

int ax_decode(State *s, const int *ids, int len, char *text, int size) {
    return llama_detokenize(s->vocab, ids, len, text, size, true, false);
}

int ax_end(State *s, int id) { return llama_vocab_is_eog(s->vocab, id); }

int ax_forward(State *s, const int *ids, int count, float *logits, float *hidden, int reset) {
    if (count < 1 || count > 512) return -2;
    if (reset) llama_memory_clear(llama_get_memory(s->ctx), true);
    if (reset) s->next = 0;
    llama_batch_ext_clear(s->batch);
    for (int i = 0; i < count; ++i) {
        auto pos = llama_batch_ext_add_token(s->batch, 0, ids[i]);
        if (pos < 0) return -3;
        llama_pos offset = s->next++;
        if (!llama_batch_ext_set_pos(s->batch, pos, &offset)) return -5;
        llama_batch_ext_set_output_logits(s->batch, pos, i == count - 1);
    }
    s->activations = hidden;
    if (hidden) std::fill(s->seen.begin(), s->seen.end(), 0);
    int status = llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch);
    llama_synchronize(s->ctx);
    s->activations = nullptr;
    if (status != 0) return status;
    auto *last = llama_get_logits_ith(s->ctx, -1);
    if (!last) return -4;
    std::memcpy(logits, last, llama_vocab_n_tokens(s->vocab) * sizeof(float));
    return 0;
}

// Two separate, caller-owned [layers, width] buffers. The first and second
// learned hc_mixed nodes feed attention and the feed-forward block respectively.
int ax_pair(State *s, const int *ids, int count, float *logits, float *attn, float *ffn) {
    if (!attn || !ffn || attn == ffn) return -6;
    const int old_site = s->site;
    s->site = 2;
    s->attention = attn;
    const int result = ax_forward(s, ids, count, logits, ffn, 1);
    s->attention = nullptr;
    s->site = old_site;
    return result;
}

int ax_attach(State *s, const char *path, float scale) {
    if (llama_set_adapters_lora(s->ctx, nullptr, 0, nullptr)) return -1;
    if (s->adapter) {
        llama_adapter_lora_free(s->adapter);
        s->adapter = nullptr;
    }
    if (!path) return 0;
    s->adapter = llama_adapter_lora_init(s->model, path);
    if (!s->adapter) return -2;
    return llama_set_adapters_lora(s->ctx, &s->adapter, 1, &scale);
}

// Calculate d^T W for each expert. Only one dequantized row per thread is retained.
int ax_rows_k(const unsigned char *base, size_t bytes, int type, int cols, int rows, int experts,
            int rank, const float *d, float *out) {
    if (type < 0 || type >= GGML_TYPE_COUNT || cols <= 0 || rows <= 0 || experts <= 0 ||
        rank < 1 || rank > 16) return -1;
    auto *traits = ggml_get_type_traits(static_cast<ggml_type>(type));
    if (!traits || (!traits->to_float && type != GGML_TYPE_F32) ||
        traits->blck_size < 1 || cols % traits->blck_size) return -2;
    const size_t stride = size_t(cols / traits->blck_size) * traits->type_size;
    if (bytes != stride * rows * experts) return -3;
    std::atomic<int> next(0);
    auto worker = [&] {
        std::vector<float> scratch(cols);
        for (int e = next++; e < experts; e = next++) {
            float *dest = out + size_t(e)*rank*cols;
            std::fill_n(dest, size_t(rank)*cols, 0.f);
            for (int r = 0; r < rows; ++r) {
                auto src = base + (size_t(e)*rows + r)*stride;
                if (type == GGML_TYPE_F32) std::memcpy(scratch.data(), src, stride);
                else traits->to_float(src, scratch.data(), cols);
                for (int k = 0; k < rank; ++k) {
                    float *row = dest + size_t(k)*cols;
                    const float scale = d[size_t(k)*rows + r];
                    for (int j = 0; j < cols; ++j) row[j] += scale * scratch[j];
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < std::min(8, experts); ++i) pool.emplace_back(worker);
    worker();
    for (auto &t : pool) t.join();
    return 0;
}

int ax_rows(const unsigned char *base, size_t bytes, int type, int cols, int rows, int experts,
            const float *d, float *out) {
    return ax_rows_k(base, bytes, type, cols, rows, experts, 1, d, out);
}
}
