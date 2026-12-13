// Knob's members. Written to be included after knob.h, which it does not
// include: compiled by itself it does not compile.
#pragma once

namespace ih {

inline Knob::Knob(int pos) : pos_(pos) {}
inline int Knob::turn(int by) { pos_ += by; return pos_; }
inline int Knob::position() const { return pos_; }

}  // namespace ih
