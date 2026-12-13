// What C++ itself gives for each case the probe makes from Julia, one
// "<case> <value>" line each. Compiled and run by test_enum_template_args_live.jl
// against the same header, with the source's own spellings.
#include <cstdio>
#include "eta/eta.hpp"

int main() {
    using namespace eta;
    std::printf("paint_default %d\n", Paint<green>().get());
    std::printf("paint_int %d\n", Paint<green>(5).get());
    std::printf("gear_default %d\n", Gear<Mode::slow>().get());
    std::printf("gear_two %d\n", Gear<Mode::slow>(5, 3).get());
    std::printf("gear_one %d\n", Gear<Mode::slow>(5).get());
    std::printf("notch_default %d\n", Notch<-16382>().get());
    std::printf("notch_int %d\n", Notch<-16382>(10).get());
    std::printf("flag_default %d\n", Flag<true>().get());
    std::printf("count_default %u\n", Count<7u>().get());
    std::printf("holder_default %d\n", Holder<Notch<-2>, blue>().get());
    std::printf("paint_blue_get %d\n", Paint<blue>(3).get());
    std::printf("paint_blue_plus %d\n", Paint<blue>(3).plus(4));
    std::printf("gear_fast_get %d\n", Gear<Mode::fast>(4, 5).get());
    std::printf("notch_minus2_get %d\n", Notch<-2>(9).get());
    return 0;
}
