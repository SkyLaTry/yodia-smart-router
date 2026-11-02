#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/mman.h>
#endif

/**
 * ye_prefetch — warm page cache for a model file (posix_fadvise WILLNEED).
 * Usage: ye_prefetch <path> [max_bytes]
 */
int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: ye_prefetch <path> [max_bytes]\n");
    return 2;
  }
  const char *path = argv[1];
  size_t max_bytes = 0;
  if (argc >= 3) max_bytes = (size_t)strtoull(argv[2], NULL, 10);

  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    perror("open");
    return 1;
  }
  struct stat st;
  if (fstat(fd, &st) != 0) {
    perror("fstat");
    close(fd);
    return 1;
  }
  size_t n = (size_t)st.st_size;
  if (max_bytes > 0 && max_bytes < n) n = max_bytes;

#ifdef __linux__
  if (posix_fadvise(fd, 0, (off_t)n, POSIX_FADV_SEQUENTIAL) != 0) {
    /* non-fatal */
  }
  if (posix_fadvise(fd, 0, (off_t)n, POSIX_FADV_WILLNEED) != 0) {
    perror("posix_fadvise");
  }
#endif

  /* Touch pages so WILLNEED has effect even without kernel advice */
  const size_t page = 4096;
  char *buf = (char *)malloc(page);
  if (!buf) {
    close(fd);
    return 1;
  }
  size_t off = 0;
  while (off < n) {
    size_t chunk = page;
    if (off + chunk > n) chunk = n - off;
    ssize_t r = pread(fd, buf, chunk, (off_t)off);
    if (r <= 0) break;
    off += (size_t)r;
  }
  free(buf);
  close(fd);
  printf("ye_prefetch ok path=%s bytes=%zu\n", path, off);
  return 0;
}
