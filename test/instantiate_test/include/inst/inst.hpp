// Fixture for test_instantiate_live.jl: functions the library's own source
// never calls, so the library has none of them until [types] instantiate
// names them. Built with -fvisibility=hidden: the library exports only what
// its source annotates (`inst::version`) and what the build emits for the
// recipe.
#pragma once

namespace inst {

// Overloaded function templates: `twice<double>` alone names two functions.
template <class T> T twice(T x) { return x + x; }
template <class T> T twice(T x, T y) { return x + y + y; }

// A function template with one overload, and one whose argument is not
// deducible from its parameters.
template <class T> T scale(T x, int k) { return x * static_cast<T>(k); }
template <class T> T zero() { return T(0); }

// Inline functions that are no template.
inline int answer() { return 42; }
inline int bump(int x) noexcept { return x + 1; }

// A record with a member function template, a static member template, and
// two const overloads of one name.
struct Acc {
    double total;
    template <class F> double apply(F f, double x) const { return f(x) + total; }
    template <class T> static T clamp(T x, T lo, T hi) { return x < lo ? lo : (x > hi ? hi : x); }
    double get() const { return total; }
    double get(double extra) const { return total + extra; }
};

// A member function template of a class template.
template <class T, int N> struct Grid {
    T cells[N];
    template <class U> U sum_as() const {
        U s = 0;
        for (int i = 0; i < N; ++i) s += static_cast<U>(cells[i]);
        return s;
    }
};

// What an entry cannot name: a virtual member and a function the headers
// only declare.
struct Shape {
    virtual ~Shape() {}
    virtual double area() const { return 1.0; }
};
int declared_only(int);

}  // namespace inst
