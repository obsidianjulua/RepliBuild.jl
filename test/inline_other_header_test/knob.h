// Knob's members are defined in inl_knob.h, which does not include this
// header (it is written to follow it) and sorts before it: the units include
// a header that only defines members after the others.
#pragma once

namespace ih {

class Knob {
 public:
  explicit Knob(int pos);
  int turn(int by);
  int position() const;

 private:
  int pos_;
};

int knob_turned(int start, int by);

}  // namespace ih
