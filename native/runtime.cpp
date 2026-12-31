// Keep the legacy bridge ABI usable by standalone reports. The optional
// thread budget is shared by ordinary inference and both live observers.
#include "bridge.cpp"

extern "C" int ax_threads(State *s, int n) {
    if (!s || !s->ctx || n < 1 || n > 128) return -1;
    llama_set_n_threads(s->ctx, n, n);
    return 0;
}
