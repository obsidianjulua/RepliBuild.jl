// test/template_dtor_test: a library class template listed in [types]
// templates whose members are also library functions with thunks.
//
// `tb::Box<int>` is returned by value by `make_box`, so its destructor is a
// function the wrapper calls (it ends the returned object), and its `count()`
// and `size()` are named like members the STL method table knows. Before the
// fix the STL table took the entry as a container and thunked those members
// a second time, and the redefinition failed the library's whole thunk
// module. `std::vector<int>` is the container beside it, which keeps its table.
#pragma once
#include <vector>

namespace tb {

template <class T>
struct Box {
    T v;
    int fired;
    Box() : v(), fired(0) {}
    explicit Box(T x) : v(x), fired(0) {}
    Box(Box&& o) noexcept : v(o.v), fired(o.fired) { o.v = T(); o.fired = 0; }
    ~Box() { v = T(); }
    T get() const { return v; }
    void fire(int n) { fired += n; }
    int count() const { return fired; }
    long size() const { return 1; }
};

Box<int> make_box(int v);
int sum(const std::vector<int>& xs);

}  // namespace tb
