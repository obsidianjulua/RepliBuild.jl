// What C++ answers for the calls probe_template_hidden.jl makes from Julia,
// one "<case> <value>" line each. test_template_members_hidden_live.jl
// compiles it with the fixture's header and hands the output to the probe.
#include <cstdio>
#include "th/th.hpp"

int main() {
    th::Acc<double> a(2.5);
    std::printf("acc_get %.17g\n", a.get());
    std::printf("acc_twice %.17g\n", a.twice());
    std::printf("acc_scaled %.17g\n", a.scaled(3.0));
    th::Box<double> b(1.0, 4.0);
    std::printf("box_width %.17g\n", b.width());
    std::printf("box_clamp_low %.17g\n", b.clamp(0.0, 0.5));
    std::printf("box_clamp_high %.17g\n", b.clamp(9.0, 0.0));
    th::Box<double> d(2.0);  // the default argument: hi = 10
    std::printf("box_default_width %.17g\n", d.width());
    return 0;
}
