// Records holding an enum this library only DECLARES: Abseil's
// `enum class FormatConversionChar : uint8_t;` (str_format/extension.h),
// defined in a header the library's own sources do not include. clang writes a
// declaration with DW_AT_byte_size and nothing else.
#pragma once
#include <cstdint>
namespace de {
enum class Conv : unsigned char;
enum class Wide : std::int64_t;
enum class Small : short;
struct Spec {               // 8 bytes, INTEGER: a byte, padding, an int
    Conv conv;
    int width;
};
struct WideSpec {           // 16 bytes, INTEGER, SSE
    Wide w;
    double scale;
};
struct Packs {              // an array of them, and one beside a float
    Small s[3];
    float f;
};
int width_of(Spec s);
int conv_of(Spec s);
Spec make_spec(int conv, int width);
Spec bump_spec(Spec s, int by);
long long wide_of(WideSpec s);
double scale_of(WideSpec s);
WideSpec make_wide(long long w, double scale);
int packs_sum(Packs p);
Packs make_packs(int a, int b, int c, float f);
}
