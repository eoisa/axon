// Isolated b13810 build, one worker/context. Extend lifetimes in the allocator's
// private graph copy. Neither the scheduler's order nor any tensor flag is edited.
#include <string_view>
#include "ggml-backend-impl.h"

namespace {
bool axon_owner(const ggml_tensor *t) {
    std::string_view name(t->name);
    const auto sep=name.rfind('-');
    if (sep==name.npos || sep+1==name.size()) return false;
    auto part=name.substr(0,sep);
    if (part!="ffn_moe_argsort" && part!="ffn_moe_weights_norm" &&
        part!="l_last" && part!="l_out") return false;
    for (char c:name.substr(sep+1)) if(c<'0' || c>'9') return false;
    return true;
}
struct AxonLifetimes {
    using Optimize=decltype(ggml_backend_i::graph_optimize);
    ggml_cgraph *graph;
    std::vector<std::pair<ggml_backend_t,Optimize>> saved;
    static inline thread_local AxonLifetimes *active=nullptr;
    AxonLifetimes(ggml_cgraph *gf,ggml_backend_sched_t scheduler):graph(gf) {
        if (!gf) return;
        for (int i=0;i<ggml_backend_sched_get_n_backends(scheduler);++i)
            remember(ggml_backend_sched_get_backend(scheduler,i));
        attach();
    }
    void remember(ggml_backend_t backend) {
        for(auto item:saved) if (item.first==backend) return;
        saved.emplace_back(backend,backend->iface.graph_optimize);
    }
    void attach() {
        GGML_ASSERT(!active);
        active=this;
        for(auto item:saved) item.first->iface.graph_optimize=dispatch;
    }
    AxonLifetimes(const AxonLifetimes&)=delete;
    AxonLifetimes& operator=(const AxonLifetimes&)=delete;
    ~AxonLifetimes() {
        if(active!=this) return;
        for(auto item:saved) item.first->iface.graph_optimize=item.second;
        active=nullptr;
    }
    static void dispatch(ggml_backend_t backend,ggml_cgraph *part,ggml_backend_graph_optimize_params *params) {
        GGML_ASSERT(active);
        for (auto item:active->saved) if (item.first==backend) {
            if (item.second) item.second(backend,part,params);
            active->keep(part,params);
            return;
        }
        GGML_ABORT("Unknown graph planner");
    }
    void keep(ggml_cgraph *part,ggml_backend_graph_optimize_params *params) const {
        // The split is a view into graph's node list. Wait for the last split
        // to finish reordering before determining the final execution node.
        const int n=ggml_graph_n_nodes(graph), m=ggml_graph_n_nodes(part);
        if (!n || !m) return;
        ggml_tensor *last=ggml_graph_node(graph,n-1);
        if (ggml_graph_node(part,m-1)!=last) return;
        for (int i=0;i<n;++i) {
            ggml_tensor *t=ggml_graph_node(graph,i);
            if (!axon_owner(t)) continue;
            if (t->view_src) t=t->view_src;
            if (t==last || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            params->add_alloc_dep(params->user_data,t,last);
        }
    }
};
}
// Compare scheduler allocations only. Does not include weights, KV or process memory.
namespace {
size_t axon_compute_bytes=0;
void axon_count_buffers(ggml_backend_sched_t scheduler) {
    axon_compute_bytes=0;
    for (int i=0;i<ggml_backend_sched_get_n_backends(scheduler);++i) {
        auto backend=ggml_backend_sched_get_backend(scheduler,i);
        axon_compute_bytes+=ggml_backend_sched_get_buffer_size(scheduler,backend);
    }
}
}
extern "C" size_t axon_buffer_bytes(){return axon_compute_bytes;}
