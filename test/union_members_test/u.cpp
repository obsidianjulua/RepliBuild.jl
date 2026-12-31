// The C half's functions compiled as C++, and the classes only C++ has.
#include "u.c"

int Derived::size() const { return (int)sizeof(*this); }
Derived make_derived(float x, int y) { Derived d; d.x = x; d.w = 9.0f; d.y = y; return d; }
int derived_sum(const Derived &d) { return (int)d.x + (int)d.w + d.y; }

Holder::Holder(int n) : heap(new int(n)) { left = n; }
Holder::Holder(const Holder &o) : heap(new int(*o.heap)) { left = o.left; }
Holder::~Holder() { delete heap; }
Holder make_holder(int n) { return Holder(n); }
