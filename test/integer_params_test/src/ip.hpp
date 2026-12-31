// Fixture of test_integer_params_live.jl: `unsigned char`, `signed char` and the
// fixed-width integers by value, alone and beside other overloads. An overload
// returns a number that says which function ran.
#pragma once
#include <cstdint>
#include <cstdarg>
namespace ip {
int of_uchar(unsigned char c) noexcept;          // a plain call
int of_schar(signed char c) noexcept;
int of_cuchar(const unsigned char c) noexcept;
int of_cschar(const signed char c) noexcept;
int64_t mixed(uint8_t a, int8_t b, uint16_t c, int16_t d, uint32_t e, int32_t f, uint64_t g, int64_t h);   // a thunk
int over(unsigned char c);      // 1000 + c
int over(int c);                // 2000 + c
int flag(uint8_t c);            // 1000 + c
int flag(bool c);               // 2000 + c
enum class Mode : int { A = 0, B = 5 };
int mode(uint8_t c);            // 1000 + c
int mode(Mode m);               // 2000 + m
int text(uint8_t c);            // 1000 + c
int text(const char *s);        // 2000 + strlen
int real(uint8_t c);            // 1000 + c
int real(double d);             // 2000 + d
int total(unsigned char n, ...) noexcept;        // n + one int
template <class T> struct Rgb { T r, g, b; Rgb(T r_, T g_, T b_) : r(r_), g(g_), b(b_) {} };
int sum(Rgb<unsigned char> c);
}
