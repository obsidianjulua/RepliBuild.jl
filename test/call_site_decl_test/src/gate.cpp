// Calls `size` and `inner` ahead of the definitions that describe the class.
// Not inside `namespace cs { … }`: clang generates a whole namespace block at
// once, with the class described first.
#include "call_site.hpp"
using cs::Gate;
int Gate::first() { return size(1) + inner(2); }
Gate::Gate(int v) : v_(v) {}
Gate::~Gate() {}
void Gate::go(int x) { v_ = x; }
int Gate::size(int a, int b) const { return v_ * 100 + a * 10 + b; }
int Gate::inner(int a, int b) const { return v_ + a + b; }
