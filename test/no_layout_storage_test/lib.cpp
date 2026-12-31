// lib.c's twin. The `noexcept` functions are plain calls, the `_t` ones go
// through a thunk.
#include <arpa/inet.h>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>

struct slot { union { sockaddr_storage storage; int raw; } u; };
static int count;
int slot_raw(const slot *s) noexcept { return s->u.raw; }
int calls() noexcept { return count; }

static int fill(int port, void *out) noexcept {
  sockaddr_in a;
  std::memset(&a, 0, sizeof a);
  a.sin_family = AF_INET;
  a.sin_port = htons((unsigned short)port);
  a.sin_addr.s_addr = htonl(0x7f000001);
  std::memcpy(out, &a, sizeof a);
  count++;
  return (int)sizeof a;
}
int name_get(int port, sockaddr *out) noexcept { return fill(port, out); }
int name_raw(int port, void *out) noexcept { return fill(port, out); }
int name_get_t(int port, sockaddr *out) { return fill(port, out); }
int name_raw_t(int port, void *out) { return fill(port, out); }
