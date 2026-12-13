// Gadget's copy constructor, destructor and value() are defined in
// gadget_impl.h, which no unit of the library includes: the DWARF has no
// definition to say where they are, so the build cannot find them. Its
// members are skipped with a reason that says what to do, and the type, which
// make_gadget returns by value, is refused by the ownership unit ALONE: Widget
// is still held and ended.
#pragma once
#include <memory>

namespace ih {

class Gadget {
 public:
  explicit Gadget(int v) : p_(std::make_shared<int>(v)) {}
  Gadget(const Gadget& rhs);
  ~Gadget();
  int value() const;

 private:
  std::shared_ptr<int> p_;
};

Gadget make_gadget(int v);

}  // namespace ih
