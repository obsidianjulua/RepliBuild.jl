#include "ex.h"
namespace ex {
Bag::Bag() : a_(3), b_(5) {}
int Bag::count() const { return 2; }
int Bag::sum() const { return a_ + b_; }
int pt_sum(const Pt &p) { return p.x + p.y; }
}  // namespace ex
