#include "points.hpp"
#include <cstring>
namespace cr {
const char *skip(const char *s) noexcept { while (*s == ' ') s++; return s; }
const char *find(const char *s, int c) noexcept { return std::strchr(s, c); }
const char *second(const char *, const char *b) noexcept { return b; }
char *put(char *dst, const char *src) noexcept { return std::strcpy(dst, src); }
const char *version() noexcept { return "1.0"; }
const char *Cursor::rest(const char *s) const noexcept { return s + at; }
}
