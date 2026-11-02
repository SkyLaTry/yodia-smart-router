#include <string.h>

/* Single heavy resident broker — LLM vs future TTS/vision. */

static char g_owner[64];

int ye_exclusive_claim(const char *owner) {
  if (!owner || !owner[0]) return -1;
  if (g_owner[0] && strcmp(g_owner, owner) != 0) return -2; /* busy */
  strncpy(g_owner, owner, sizeof(g_owner) - 1);
  g_owner[sizeof(g_owner) - 1] = 0;
  return 0;
}

int ye_exclusive_release(const char *owner) {
  if (!owner) return -1;
  if (strcmp(g_owner, owner) != 0) return -2;
  g_owner[0] = 0;
  return 0;
}

const char *ye_exclusive_owner(void) { return g_owner[0] ? g_owner : ""; }
