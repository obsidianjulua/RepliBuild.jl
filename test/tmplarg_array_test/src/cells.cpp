#include "cells.hpp"

static int misaligned = -1;

template <class R> static float weighed(const R& s) {
    const float* p = reinterpret_cast<const float*>(&s);
    float r = 0;
    for (unsigned i = 0; i < sizeof(R) / sizeof(float); ++i) r += (i + 1) * p[i];
    return r;
}
template <class R> static R filled(float x) {
    R s;
    // Read through a volatile, or the compiler folds the test: it knows the alignment.
    volatile std::uintptr_t at = reinterpret_cast<std::uintptr_t>(&s);
    misaligned = int(at % 16);
    float* p = reinterpret_cast<float*>(&s);
    for (unsigned i = 0; i < sizeof(R) / sizeof(float); ++i) p[i] = x + i;
    return s;
}
int ta_last_misalignment() { return misaligned; }

#define TA_DEFINE(R)                                                                         \
    float ta_sum_##R(R s) { return weighed(s); }                                             \
    float ta_odd_##R(long, long, long, long, long, long, long g, R s) { return g + weighed(s); } \
    float ta_even_##R(long, long, long, long, long, long, long g, long h, R s) { return g + h + weighed(s); } \
    R ta_make_##R(float x) { return filled<R>(x); }

TA_DEFINE(SmallEnum) TA_DEFINE(SmallNeg) TA_DEFINE(SmallShort) TA_DEFINE(SmallGrid) TA_DEFINE(SmallSame)
TA_DEFINE(MidEnum) TA_DEFINE(MidSame)
TA_DEFINE(BigEnum) TA_DEFINE(BigNeg) TA_DEFINE(BigShort) TA_DEFINE(BigSame)
TA_DEFINE(HugeEnum) TA_DEFINE(HugeSame)

double ta_mixed_sum(MixedEnum m) { return m.w[0].i + 10.0 * m.w[1].i + 100.0 * m.d; }
MixedEnum ta_mixed_make(int a, int b, double d) { return {{{a}, {b}}, d}; }

static int add_one(int x) { return x + 1; }
static int twice(int x) { return 2 * x; }
double ta_slot_run(HoldsSlot h, int x) { return h.s.f(x) * h.s.w; }
HoldsSlot ta_slot_make(double w) { return {{add_one, w}}; }
int ta_steps_run(TwoSteps t, int x) { return t.f[0](x) * 100 + t.f[1](x); }
TwoSteps ta_steps_make() { return {{add_one, twice}}; }
