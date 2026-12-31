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
