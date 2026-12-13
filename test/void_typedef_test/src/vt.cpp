#include "vt.hpp"

namespace vt {
nothing store_plain(int* p, int x) { *p = x; }
nothing2 store_tt(int* p, int x) { *p = x + 1; }
const nothing store_cq(int* p, int x) { *p = x + 2; }
cnothing store_cv(int* p, int x) { *p = x + 3; }
alias_void<int> store_alias(int* p, int x) { *p = x + 4; }
std::void_t<int, long> store_voidt(int* p, int x) { *p = x + 5; }
int is_set(nothing* q) { return q != nullptr && *static_cast<int*>(q) != 0; }
nothing* pass_through(nothing* q) { return q; }

std::enable_if<true, void>::type Box::set(int x) { v = x; }
nothing2 Box::add(int x) { v += x; }
Box* box_new() { return new Box{0}; }
void box_delete(Box* b) { delete b; }
int box_value(const Box* b) { return b->v; }
}
