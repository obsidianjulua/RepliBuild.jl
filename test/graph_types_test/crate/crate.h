#pragma once
#include "box.h"

namespace gt {

// Reads and changes a Box<int> the caller owns.
int crate_open(const Box<int> &b);
void crate_fill(Box<int> *b, int v);
Box<int> crate_make(int v);
int crate_total(int k);

// A function of this library's own header that nothing calls.
template <class T>
T crate_scale(T v) { return v * T(3); }

}  // namespace gt
