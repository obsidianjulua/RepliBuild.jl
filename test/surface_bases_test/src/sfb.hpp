#pragma once
// Classes a wrapped function names, and what only they name: their bases and
// what their containers hold (test_surface_bases_live.jl, built with
// `[wrap] surface_types_only = true`).
#include <memory>
#include <vector>
namespace sfb {
struct Weight { double w; };
struct Item : Weight { long n; };            // 16 bytes: w in an SSE register, n in a general one
Item make_item(double w, long n);
double item_total(Item i);                   // w + 100 n
double item_total_ref(const Item &i);

struct Root { int root; };
template <int I> struct Mid : Root { int mid[I]; };
struct Leaf : Mid<2> { int leaf; };          // two bases up, through a template
Leaf make_leaf(int r, int a, int b, int l);
int leaf_total(Leaf l);                      // root + 10 mid[0] + 100 mid[1] + 1000 leaf

typedef float lanes __attribute__((vector_size(16)));
struct Quad { union { float v[4]; lanes data; }; };
struct Tagged : Quad { long id; };           // 32 bytes, aligned to 16: in memory
double tagged_total(long a, long b, long c, long d, long e, long f, long g, Tagged t);

struct VBase { int vb; };
struct VDerived : virtual VBase { int vd; };
VDerived *shared_vderived();                 // {vb 3, vd 4}

template <class T> struct Pt { T x, y; };
std::vector<Pt<long>> points(int n);         // {i, 2i}
long points_total(const std::vector<Pt<long>> &v);

struct Held { long h; };
struct Box { std::shared_ptr<Held> held; };
Box *shared_box();                           // held->h == 9

struct Unused { int nothing_names_it; };     // dropped
int touch();                                 // 1
}
