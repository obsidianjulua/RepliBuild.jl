#include "closures.h"

#include <algorithm>
#include <vector>

// libstdc++ spells both closures `__conditional<true>::type<L, L &>`, the first
// typedef that names them (llama.cpp's std::all_of and std::stable_partition).
int count_front(const Row *r, int n) {
    std::vector<Row> v(r, r + n);
    auto it = std::stable_partition(v.begin(), v.end(), [](const Row &x) { return x.v > 0; });
    return (int)(it - v.begin());
}

int all_zero(const float *p, int n) {
    return std::all_of(p, p + n, [](float x) { return x == 0.0f; }) ? 1 : 0;
}

int cl::with_named(const cl::Named &n, int x) { return n.t(x) + n.bias; }

int guarded(int x) {
    int k = 5;
    auto add = [k](int y) { return y + k; };
    cl::Guard<decltype(add)> g{add, 0};
    cl::Id<decltype(add)> copy = add;
    int r = g.call(x);
    return r + g.hits + copy(1);
}

int from_header(int x) { return cl::in_header(x); }
