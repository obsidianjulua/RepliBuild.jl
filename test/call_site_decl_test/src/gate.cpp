// Calls `size` and `inner` ahead of the definitions that describe the class.
#include "call_site.hpp"
namespace cs {
int Gate::first() { return size(1) + inner(2); }
Gate::Gate(int v) : v_(v) {}
Gate::~Gate() {}
void Gate::go(int x) { v_ = x; }
int Gate::size(int a, int b) const { return v_ * 100 + a * 10 + b; }
int Gate::inner(int a, int b) const { return v_ + a + b; }
}
