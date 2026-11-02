#include <stddef.h>

/* Opaque runtime shell — will spawn/link llama-server ExactPath. */
typedef struct YeRuntime {
  void *llama_handle;
  int port;
  int quality_mode;
} YeRuntime;

int ye_runtime_init(YeRuntime *rt, int port) {
  if (!rt) return -1;
  rt->llama_handle = 0;
  rt->port = port > 0 ? port : 18766;
  rt->quality_mode = 0; /* verified */
  return 0;
}

int ye_runtime_shutdown(YeRuntime *rt) {
  if (!rt) return -1;
  rt->llama_handle = 0;
  return 0;
}

/** Speculative decode policy hook — off until profile says it wins. */
int ye_runtime_set_speculation(YeRuntime *rt, int enabled, const char *draft) {
  (void)rt;
  (void)enabled;
  (void)draft;
  return 0;
}
