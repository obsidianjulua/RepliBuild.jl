// A class declared here, whose inline members are defined in widget_impl.h
// (yaml-cpp's node/node.h and node/impl.h; abseil's and folly's "-inl.h").
// The library is built at -O2, so lib.cpp inlines every use and leaves no
// symbol for any of them: the build's units define them, and only find them
// through the DWARF's definitions, which name widget_impl.h.
#pragma once
#include <memory>
#include <string>

namespace ih {

int made();     // Widgets constructed, by any constructor
int ended();    // Widgets destroyed

class Widget {
 public:
  Widget();
  explicit Widget(int v);
  Widget(const Widget& rhs);
  ~Widget();
  int get() const;
  void set(int v);
  bool shared_with(const Widget& rhs) const;

 private:
  std::string tag_;
  std::shared_ptr<int> p_;
};

Widget make(int v);              // returns by value: an object the wrapper holds and ends
int cxx_make_get(int v);         // C++'s own answer for make(v).get()

}  // namespace ih
