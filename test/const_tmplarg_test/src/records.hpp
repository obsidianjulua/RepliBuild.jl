// Records whose base or member is a class template instantiated on a `const`
// type: the shape of Eigen's expression types (`Transpose<const M>` derives
// from `TransposeImpl<const M, Dense>`, `Ref<const M>`, `Map<const V>`). The
// `const` is part of the base's and the member's name, and every one of these
// crosses a call by value.
#pragma once
namespace ct {
template <class T> struct Base {};                       // empty, like a CRTP base
template <class T> struct Ptr { T* p; };
template <class T> struct Head { T h; };                 // a base with data
template <class T> struct Pair2 { T a; T b; };

template <class T> struct View : Base<const T> {        // INTEGER, INTEGER
    Ptr<const T> data;
    long n;
};
template <class T> struct Tagged : Head<const T> {      // SSE, SSE: the base holds the first double
    T t;
};
struct Mixed {                                           // SSE (two floats), INTEGER
    Pair2<const float> f;
    int k;
};

View<double> make_view(const double* p, long n);
long view_size(View<double> v);
double view_first(View<double> v);
View<double> view_advance(View<double> v, long k);

Tagged<double> make_tagged(double h, double t);
double tagged_diff(Tagged<double> x);
Tagged<double> tagged_swap(Tagged<double> x);

Mixed make_mixed(float a, float b, int k);
double mixed_sum(Mixed m);
Mixed mixed_bump(Mixed m, int by);
}
