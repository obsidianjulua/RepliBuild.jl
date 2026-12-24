// test_cstring_return_live.jl: points.c in C++. noexcept, so every wrapper is
// a plain ccall.
#pragma once
namespace cr {
const char *skip(const char *s) noexcept;
const char *find(const char *s, int c) noexcept;
const char *second(const char *a, const char *b) noexcept;
char *put(char *dst, const char *src) noexcept;
const char *version() noexcept;

struct Cursor {
    int at;
    const char *rest(const char *s) const noexcept;
};
}
