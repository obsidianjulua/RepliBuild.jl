// Lamp's members are defined in lamp_impl.h, an implementation header for
// one translation unit: it also defines a variable with external linkage. A
// unit including it again would define that variable twice, so it is left
// out and Lamp's members are skipped.
#pragma once

namespace ih {

class Lamp {
 public:
  explicit Lamp(int w);
  int glow() const;

 private:
  int w_;
};

int lamp_glow(int w);

}  // namespace ih
