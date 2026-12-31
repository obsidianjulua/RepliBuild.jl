/* getsockname's shape (libuv's `uv_tcp_getsockname`): the caller's storage is a
 * `struct sockaddr_storage`, the function takes it as another type of pointer.
 * `calls` says how often a pointer reached a function. lib.cpp is its twin. */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <string.h>
#include <sys/socket.h>

struct slot { union { struct sockaddr_storage storage; int raw; } u; };
static int count;
int slot_raw(const struct slot *s) { return s->u.raw; }
int calls(void) { return count; }

static int fill(int port, void *out) {
  struct sockaddr_in a;
  memset(&a, 0, sizeof a);
  a.sin_family = AF_INET;
  a.sin_port = htons((unsigned short)port);
  a.sin_addr.s_addr = htonl(0x7f000001);
  memcpy(out, &a, sizeof a);
  count++;
  return (int)sizeof a;
}
int name_get(int port, struct sockaddr *out) { return fill(port, out); }
int name_raw(int port, void *out) { return fill(port, out); }
