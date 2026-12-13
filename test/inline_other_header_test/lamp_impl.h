// Lamp's members, and a variable with external linkage: for lib.cpp alone.
#pragma once
#include "lamp.h"

namespace ih {

int lamps_lit = 0;

inline Lamp::Lamp(int w) : w_(w) { ++lamps_lit; }
inline int Lamp::glow() const { return w_ * 2; }

}  // namespace ih
