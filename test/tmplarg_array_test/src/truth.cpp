// What C++ gives for the calls probe.jl makes, one `name value` line each.
#include "cells.hpp"
#include <cstdio>

template <class R> static R counted() {
    R s;
    float* p = reinterpret_cast<float*>(&s);
    for (unsigned i = 0; i < sizeof(R) / sizeof(float); ++i) p[i] = i + 1;
    return s;
}
#define TA_PRINT(R)                                                                          \
    std::printf("sum_" #R " %.9g\n", ta_sum_##R(counted<R>()));                              \
    std::printf("odd_" #R " %.9g\n", ta_odd_##R(1, 2, 3, 4, 5, 6, 7, counted<R>()));         \
    std::printf("even_" #R " %.9g\n", ta_even_##R(1, 2, 3, 4, 5, 6, 7, 8, counted<R>()));    \
    std::printf("make_" #R " %.9g\n", ta_sum_##R(ta_make_##R(2.5f)));

int main() {
    TA_PRINT(SmallEnum) TA_PRINT(SmallNeg) TA_PRINT(SmallShort) TA_PRINT(SmallGrid) TA_PRINT(SmallSame)
    TA_PRINT(MidEnum) TA_PRINT(MidSame)
    TA_PRINT(BigEnum) TA_PRINT(BigNeg) TA_PRINT(BigShort) TA_PRINT(BigSame)
    TA_PRINT(HugeEnum) TA_PRINT(HugeSame)
    std::printf("mixed %.9g\n", ta_mixed_sum(ta_mixed_make(3, -4, 0.5)));
    std::printf("slot %.9g\n", ta_slot_run(ta_slot_make(2.5), 6));
    std::printf("steps %d\n", ta_steps_run(ta_steps_make(), 6));
}
