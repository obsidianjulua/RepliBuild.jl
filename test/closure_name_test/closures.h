#pragma once

struct Row { int v; };

namespace cl {
template <class F> using Id = F;

// A class template of the library's over the closure it is given.
template <class F> struct Guard {
    F f;
    int hits;
    int call(int x) { ++hits; return f(x); }
};
template <class F> int run(Guard<F> g, int x) { return g.call(x); }

// A closure with a name a user of the header can write.
inline auto twice = [](int x) { return 2 * x; };
using Twice = decltype(twice);
struct Named { Twice t; int bias; };
int with_named(const Named &n, int x);

// A closure of an inline function has linkage, and so has `run` over it: the
// library exports that instance.
inline int in_header(int x) {
    int k = 3;
    auto times = [k](int y) { return y * k; };
    Guard<decltype(times)> g{times, 0};
    return run(g, x);
}
}

extern "C" int count_front(const Row *r, int n);
extern "C" int all_zero(const float *p, int n);
extern "C" int guarded(int x);
extern "C" int from_header(int x);
