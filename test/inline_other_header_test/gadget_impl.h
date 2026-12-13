// Gadget's members. Shipped with the library, included by none of its units.
#pragma once
#include "gadget.h"

namespace ih {

inline Gadget::Gadget(const Gadget& rhs) : p_(rhs.p_) {}
inline Gadget::~Gadget() = default;
inline int Gadget::value() const { return *p_; }

}  // namespace ih
