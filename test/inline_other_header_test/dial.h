// Dial's members are defined in dial_impl.h, which needs dial_config.h
// included before it and does not include it: no unit can include it, so
// Dial's members are skipped, and everything else keeps its rows.
#pragma once

namespace ih {

class Dial {
 public:
  explicit Dial(int v);
  int read() const;

 private:
  int v_;
};

int dial_read(int v);

}  // namespace ih
