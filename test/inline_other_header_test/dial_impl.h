// Dial's members. Uses kDialScale from dial_config.h without including it.
#pragma once
#include "dial.h"

namespace ih {

inline Dial::Dial(int v) : v_(v * kDialScale) {}
inline int Dial::read() const { return v_; }

}  // namespace ih
