#pragma once

namespace ty {
// A class template over the closure it is given, with static data members.
template <class F> struct Tally {
    static int count;
    enum class Mode : int { Off, On };
    static Mode mode;
    F f;
    int extra;
    int call(int x) { ++count; return f(x); }
};
template <class F> int Tally<F>::count = 40;
template <class F> typename Tally<F>::Mode Tally<F>::mode = Tally<F>::Mode::On;

// Two bases, so the class over a closure gets upcast helpers.
struct Left { int l = 1; virtual ~Left() = default; virtual int left() { return l; } };
struct Right { int r = 2; virtual ~Right() = default; virtual int right() { return r; } };
template <class F> struct Both : Left, Right {
    F f;
    Both() : f() {}
    int right() override { return f(r); }
};

// A closure a user of the header can name: decltype(ty::twice).
inline auto twice = [](int x) { return 2 * x; };
using Twice = decltype(twice);

// One a function returns: decltype(ty::adder(1)).
inline auto adder(int k) { return [k](int x) { return x + k; }; }
using Adder = decltype(adder(1));

// One nobody outside the function can name, whose instances still have linkage.
inline int hidden(int x) {
    int k = 3;
    auto times = [k](int y) { return y * k; };
    Tally<decltype(times)> t{times, 0};
    int r = t.call(x);
    return r + Tally<decltype(times)>::count;
}
// The same, and one place in the source for the closures of two instances.
template <class T> int hidden_in(T x) {
    auto same = [](int y) { return y + (int)sizeof(T); };
    Tally<decltype(same)> t{same, 0};
    return t.call((int)x);
}

int use(Tally<Twice> &t, int x);
int use_adder(Tally<Adder> &t, int x);
int use_both(Both<Twice> *b);
Both<Twice> *make_both();
}

extern "C" int run_hidden(int x);
