#include "ip.hpp"
#include <cstring>
namespace ip {
int of_uchar(unsigned char c) noexcept { return c; }
int of_schar(signed char c) noexcept { return c; }
int of_cuchar(const unsigned char c) noexcept { return c; }
int of_cschar(const signed char c) noexcept { return c; }
int64_t mixed(uint8_t a, int8_t b, uint16_t c, int16_t d, uint32_t e, int32_t f, uint64_t g, int64_t h)
{ return a + 2 * b + 3 * c + 4 * d + 5 * int64_t(e) + 6 * int64_t(f) + 7 * int64_t(g) + 8 * h; }
int over(unsigned char c) { return 1000 + c; }
int over(int c) { return 2000 + c; }
int flag(uint8_t c) { return 1000 + c; }
int flag(bool c) { return 2000 + c; }
int mode(uint8_t c) { return 1000 + c; }
int mode(Mode m) { return 2000 + int(m); }
int text(uint8_t c) { return 1000 + c; }
int text(const char *s) { return 2000 + int(std::strlen(s)); }
int real(uint8_t c) { return 1000 + c; }
int real(double d) { return 2000 + int(d); }
int total(unsigned char n, ...) noexcept { va_list a; va_start(a, n); int r = n + va_arg(a, int); va_end(a); return r; }
int sum(Rgb<unsigned char> c) { return c.r + c.g + c.b; }
template struct Rgb<unsigned char>;
}
