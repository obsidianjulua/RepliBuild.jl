#include "spec.h"
namespace de {
int width_of(Spec s) { return s.width; }
int conv_of(Spec s) { return static_cast<int>(s.conv); }
Spec make_spec(int conv, int width) { return Spec{static_cast<Conv>(conv), width}; }
Spec bump_spec(Spec s, int by) { return Spec{static_cast<Conv>(static_cast<int>(s.conv) + by), s.width * by}; }
long long wide_of(WideSpec s) { return static_cast<long long>(s.w); }
double scale_of(WideSpec s) { return s.scale; }
WideSpec make_wide(long long w, double scale) { return WideSpec{static_cast<Wide>(w), scale}; }
int packs_sum(Packs p) { return static_cast<int>(p.s[0]) + static_cast<int>(p.s[1]) * 10 + static_cast<int>(p.s[2]) * 100 + static_cast<int>(p.f); }
Packs make_packs(int a, int b, int c, float f) { return Packs{{static_cast<Small>(a), static_cast<Small>(b), static_cast<Small>(c)}, f}; }
}
