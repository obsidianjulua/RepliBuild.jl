/* Structs of system headers that the library fills through a pointer the caller
 * gives (libuv's `uv_ip4_addr(const char *, int, struct sockaddr_in *)`). */
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

int addr_make(int port, struct sockaddr_in *out) {
  memset(out, 0xAB, sizeof *out);
  out->sin_family = AF_INET;
  out->sin_port = htons((unsigned short)port);
  out->sin_addr.s_addr = htonl(0x7f000001);
  return (int)sizeof *out;
}
int addr_port(const struct sockaddr_in *in) { return ntohs(in->sin_port); }
/* Taken as an opaque address, as every socket function takes one. */
int addr_family(const struct sockaddr *a) { return a->sa_family; }
int addr6_loopback(struct sockaddr_in6 *a) {
  memset(a, 0, sizeof *a);
  a->sin6_family = AF_INET6;
  a->sin6_addr.s6_addr[15] = 1;
  return (int)sizeof *a;
}

/* A union, 40 bytes. */
int lock_init(pthread_mutex_t *m) { return pthread_mutex_init(m, 0); }
int lock_try(pthread_mutex_t *m) { return pthread_mutex_trylock(m); }
int lock_release(pthread_mutex_t *m) { return pthread_mutex_unlock(m); }
int lock_size(void) { return (int)sizeof(pthread_mutex_t); }

int broken_down(long t, struct tm *out) {
  time_t x = t;
  return gmtime_r(&x, out) == 0;
}
int span_of(double seconds, struct timespec *out) {
  out->tv_sec = (time_t)seconds;
  out->tv_nsec = (long)((seconds - (double)out->tv_sec) * 1e9);
  return 0;
}

/* C's two names in one: `struct stat` and a function `stat`. */
#undef stat
int stat(const char *restrict path, struct stat *restrict out) {
  memset(out, 0, sizeof *out);
  out->st_size = (long)strlen(path);
  out->st_mtim.tv_sec = 77;
  return 0;
}
int stat_size(void) { return (int)sizeof(struct stat); }

/* A record of the library that holds one by value. */
struct conn { int fd; struct sockaddr_in peer; };
int conn_open(struct conn *c) { c->fd = 3; return addr_make(99, &c->peer); }

/* Only declared, and only handed out. */
struct ctx;
static int the_ctx;
struct ctx *ctx_get(void) { return (struct ctx *)&the_ctx; }
int ctx_id(struct ctx *c) { return c == (struct ctx *)&the_ctx ? 41 : -1; }
void timer_get(struct itimerspec **out) {
  static struct itimerspec x;
  x.it_value.tv_sec = 4;
  *out = &x;
}
int is_stdout(FILE *f) { return f == stdout; }
