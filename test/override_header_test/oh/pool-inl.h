// An implementation header the library compiles once: a second unit that
// includes it defines meter::read twice.
#pragma once
#include "oh/pool.h"
namespace oh {
int meter::read(policy p) const { return p == policy::drop ? -1 : 1; }
}  // namespace oh
