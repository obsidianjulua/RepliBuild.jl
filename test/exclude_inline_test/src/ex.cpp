#include "ex.h"
namespace ex {
Bag::Bag() : a_(3), b_(5) {}
int Bag::count() const { return 2; }
int Bag::sum() const { return a_ + b_; }
int pt_sum(const Pt &p) { return p.x + p.y; }

namespace detail {
int helper(int x) { return x + 1; }
template <class T> T twice(T x) { return x + x; }
template int twice<int>(int);
}  // namespace detail
template <class T> typename detail::traits<T>::type api(T x) { return detail::twice(x) + detail::helper(x); }
template detail::traits<int>::type api<int>(int);
}  // namespace ex
