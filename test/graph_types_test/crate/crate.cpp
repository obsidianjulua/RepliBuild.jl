#include "crate.h"
#include "part.h"

extern "C" int cside_add(int a, int b);

namespace gt {
int crate_open(const Box<int> &b) { return b.get() * 100 + b.sets(); }
void crate_fill(Box<int> *b, int v) { b->set(v); }
Box<int> crate_make(int v) { return Box<int>(v); }
int crate_total(int k) { return cside_add(part_count(k), box_version()); }
}
