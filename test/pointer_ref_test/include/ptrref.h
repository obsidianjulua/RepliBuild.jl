// A reference to a pointer is the address of a pointer
// (test_pointer_references_live.jl). Every function here reads or writes a
// pointer through a reference, so a wrapper that passes an object where the
// address of a pointer is wanted reads the object's bytes as a pointer.
#pragma once

namespace pr {

struct Top { int v; };

int read_ref(Top *const &p);                 // p->v
void set_out(Top *&out, Top *to);            // out = to
int read_cref(const Top *const &p);          // p->v + 1

// The same through a plain call (`noexcept`: no thunk).
int read_ref_nx(Top *const &p) noexcept;     // p->v + 2
void set_out_nx(Top *&out, Top *to) noexcept;

// One name, a pointer and a reference to a pointer: two Julia methods.
int pick(Top *p);                            // p->v + 1000
int pick(Top *const &p);                     // p->v + 2000

// Two classes nested in two others under one short name: the wrapper names
// each by its scope (`A::V`, `B::V`).
struct A { struct V { int v; }; };
struct B { struct V { double w; }; };

int read_scoped(const A::V *const &p);       // p->v
double read_b(const B::V *p);                // p->w

// A class template instantiated on a pointer to such a class, whose inline
// constructor takes `const T1&` and `const T2&`: references to pointers
// (ReactPhysics3D's Pair<const QHHalfEdgeStructure::Vertex*, ...>).
template <class T1, class T2>
struct Pair {
    T1 first;
    T2 second;
    Pair(const T1 &a, const T2 &b) : first(a), second(b) {}
};

int pair_sum(const Pair<const A::V *, const A::V *> &p);   // first->v + second->v

} // namespace pr
