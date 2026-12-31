// The same through a plain call (`noexcept`) and through a thunk, and what only
// C++ has: a standard-library class behind a pointer, and a tag.
#include <cstring>
#include <ctime>
#include <new>
#include <netinet/in.h>
#include <optional>

namespace sys {
int addr_make(int port, sockaddr_in *out) noexcept {
  std::memset(out, 0xAB, sizeof *out);
  out->sin_family = AF_INET;
  out->sin_port = htons((unsigned short)port);
  return (int)sizeof *out;
}
int addr_port(const sockaddr_in *in) { return ntohs(in->sin_port); }
int span_of(double seconds, timespec *out) {
  out->tv_sec = (time_t)seconds;
  out->tv_nsec = 5;
  return (int)sizeof *out;
}
bool digit_plain(char c, std::optional<int> *out) noexcept {
  if (c < '0' || c > '9') return false;
  *out = c - '0';
  return true;
}
bool digit(char c, std::optional<int> *out) { return digit_plain(c, out); }
int tag_value(std::nothrow_t, int x) { return x + 1; }
int tag_pointer(const std::nothrow_t *t, int x) noexcept { return t ? x + 2 : -1; }

struct Conn { int fd; sockaddr_in peer; };
int conn_open(Conn *c) noexcept { c->fd = 3; return addr_make(99, &c->peer); }
}
