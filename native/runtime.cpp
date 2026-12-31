// Keep the legacy bridge ABI usable by standalone reports. The optional
// thread budget is shared by ordinary inference and both live observers.
#include "bridge.cpp"

extern "C" int ax_threads(State *s, int n) {
    if (!s || !s->ctx || n < 1 || n > 128) return -1;
    llama_set_n_threads(s->ctx, n, n);
    return 0;
}
// Called once at chat startup, before attaching an adapter or sending tokens.
// The editor continues to use its original context and batch sizes.
extern "C" int ax_context(State *s, int requested) {
    if (!s || !s->ctx || s->next || s->adapter || requested<1 || requested>8192) return -1;
    const int limit=std::min(requested, llama_model_n_ctx_train(s->model));
    if (limit<=2048) return limit;
    llama_batch_ext_free(s->batch);
    s->batch=nullptr;
    llama_free(s->ctx);
    s->ctx=nullptr;
    auto cp=llama_context_default_params();
    cp.n_ctx=limit;
    cp.n_batch=cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=std::clamp(int(std::thread::hardware_concurrency()/2),1,10);
    cp.cb_eval=capture;
    cp.cb_eval_user_data=s;
    s->ctx=llama_init_from_model(s->model,cp);
    if (!s->ctx) return -1;
    s->batch=llama_batch_ext_init(s->ctx);
    return s->batch ? limit : -1;
}

extern "C" int ax_dialog(State *s, const char **roles, const char **text, int count,
                         char *out, int size) {
    if (!s || !roles || !text || count<1 || count>257 || size<=0) return -1;
    const auto *tmpl=llama_model_chat_template(s->model,nullptr);
    if (!tmpl) return -1;
    try {
        std::vector<llama_chat_message> history;
        for(int i=0; i<count; ++i) history.push_back({roles[i],text[i]});
        return llama_chat_apply_template(tmpl,history.data(),history.size(),true,out,size);
    } catch (const std::exception &) { return -1; }
}
// Doctor runs this directly on one backend in a short-lived process. No scheduler
// or CPU fallback is involved when a GPU is requested.
#include "ggml-alloc.h"
extern "C" int ax_probe(int target) {
    try {
        ggml_backend_dev_t dev = nullptr;
        if (target == 2) {
            auto gpus = cuda_devices();
            if (!gpus.empty()) dev = gpus.front();
        } else if (target == 1) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        } else if (target == 0) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        }
        if (!dev) return 0;
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(dev, nullptr), ggml_backend_free);
        if (!backend) return -1;

        ggml_init_params params = {ggml_graph_overhead_custom(16, false) + 32 * ggml_tensor_overhead(),
                                   nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        if (!ctx) return -1;
        auto a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 32, 4);
        auto b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 32, 2);
        auto product = ggml_mul_mat(ctx.get(), a, b);
        if (!ggml_backend_supports_op(backend.get(), product)) return -1;
        auto graph = ggml_new_graph_custom(ctx.get(), 16, false);
        ggml_build_forward_expand(graph, product);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
        if (!buffer) return -1;
        float x[128], y[64], result[8] = {};
        for (size_t i = 0; i < 128; ++i) x[i] = float(i / 32 + 1);
        for (size_t i = 0; i < 64; ++i) y[i] = i < 32 ? 1.0f : -2.0f;
        ggml_backend_tensor_set(a, x, 0, sizeof(x));
        ggml_backend_tensor_set(b, y, 0, sizeof(y));
        if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) return -1;
        ggml_backend_tensor_get(product, result, 0, sizeof(result));
        for (int i = 0; i < 8; ++i)
            if (result[i] != float((i % 4 + 1) * (i < 4 ? 32 : -64))) return -1;
        return 1;
    } catch (...) {
        return -1;
    }
}
