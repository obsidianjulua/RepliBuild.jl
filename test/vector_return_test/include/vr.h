// test/vector_return_test — the name of a function template whose return
// type is a GCC/clang vector type (test_vector_return_names_live.jl).
//
// Itanium mangles a function template's return type, the demangler prints it
// first, and a vector type prints with a paren group:
//   double __vector(2) vx::splat<double __vector(2)>(double)
// Cut at that paren, every such function was named `__vector` with no class
// (Hub eigen's packet math, `pset1<Packet4d>` and 227 more), and the wrapper
// had one Julia function `_vector` for all of them.
#pragma once

namespace vx {
typedef double v2d __attribute__((vector_size(16)));
typedef float v4f __attribute__((vector_size(16)));

// By value: no thunk carries a vector by value yet, so these are refusals,
// each under its own name.
template <class P> P splat(double x) { return P{} + x; }
template <class P> P twice(const P &a) { return a + a; }

// A pointer and a reference to one: called.
template <class P> P *at(P *p, int i) { return p + i; }
template <class P> P &pick(P &a, P &b, int second) { return second ? b : a; }

// A vector that is no return type was always named right.
double first(const v2d &a);
float lane(const v4f *a, int i);
}
