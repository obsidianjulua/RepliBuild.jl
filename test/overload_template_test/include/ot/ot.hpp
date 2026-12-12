// Fixture for test_overload_template_live.jl: plain functions whose overload
// set also holds a function template of the same name. C++ deduces nothing
// from the address of such a set, so a row that takes the address through a
// helper deducing the return type names nothing. The library's own source
// calls none of them, and it is built with -fvisibility=hidden.
#pragma once

namespace ot {

// The forced unit's members: inline, declared beside member templates of
// their name, called by nothing in the library. Each template, called with
// the plain member's argument types, would give a value the probe tells
// apart from the plain member's.
struct Meter {
    double v;
    // Non-const, beside a template.
    void set(double x) { v = x; }
    template <class T> void set(const T* p) { v = double(*p) + 1000.0; }
    // Const, beside a const template that a call with a double reaches as
    // well as the plain member (a tie, which goes to the plain member).
    double scaled(double k) const { return v * k; }
    template <class T> double scaled(T&& k) const { return -1.0; }
    // A non-const and a const twin, each beside a template.
    double& at(int i) { return v; }
    const double& at(int i) const { return v; }
    template <class K> double& at(const K* k) { return v; }
    template <class K> const double& at(const K* k) const { return v; }
    // Static, beside a static template.
    static int twice(int x) { return 2 * x; }
    template <class T> static T twice(T* p) { return T(-1); }
    // An operator beside an operator template.
    Meter& operator+=(const Meter& o) { v += o.v; return *this; }
    template <class T> Meter& operator+=(const T& x) { v = -1.0; return *this; }
    // A `const` scalar return, which a call's type drops.
    const int whole() const { return int(v); }
    template <class T> T whole(T scale) const { return T(-1); }
    // Control: nothing beside it.
    double get() const { return v; }
};

// What [types] instantiate names: the same shapes, and free functions.
struct Box {
    double v;
    void put(double x) { v = x; }
    template <class T> void put(const T* p) { v = double(*p) + 1000.0; }
    double peek(int k) const { return v + k; }
    template <class T> double peek(T&& k) const { return -1.0; }
    static int half(int x) { return x / 2; }
    template <class T> static T half(T* p) { return T(-1); }
    Box& operator-=(const Box& o) { v -= o.v; return *this; }
    template <class T> Box& operator-=(const T& x) { v = -1.0; return *this; }
};
inline double triple(double x) { return 3.0 * x; }
template <class T> T triple(T* p) { return T(-1); }
inline Box& operator<<(Box& b, int x) { b.v = x; return b; }
template <class T> Box& operator<<(Box& b, const T& x) { b.v = -1.0; return b; }
// A function template named without its argument, which C++ deduces from
// the parameter list the entry gives.
template <class T> T square(T x) { return x * x; }

}  // namespace ot
