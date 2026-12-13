// Inline member functions whose symbols carry an ABI tag, defined in the
// class body and called by nothing in the library. Under libstdc++ every
// function returning `std::string` (by value or by `const&`) whose parameters
// do not name one is tagged `[abi:cxx11]`: `text[abi:cxx11]() const`,
// `_ZNK2at5Label4textB5cxx11Ev`. The tag is part of the symbol, never of what
// a source file writes. test_abi_tagged_inline_methods_live.jl builds this,
// wraps it, and calls each member from a child.
#pragma once
#include <string>

namespace at {

class Label {
 public:
  explicit Label(const std::string& s) : s_(s) {}
  // Tagged by the return type, by reference and by value.
  const std::string& text() const { return s_; }
  std::string upper() const {
    std::string u = s_;
    for (auto& c : u) c = (c >= 'a' && c <= 'z') ? char(c - 'a' + 'A') : c;
    return u;
  }
  // Tagged, with a default argument: the forced unit's short call.
  std::string pad(int width, char fill = '.') const {
    std::string r = s_;
    while (int(r.size()) < width) r += fill;
    return r;
  }
  // Tagged and static, with a default argument: the short call on no object.
  static std::string repeat(char c, int n = 3) { return std::string(n, c); }
  // Tagged, an operator.
  std::string operator()(int n) const { return s_.substr(0, n); }
  // An explicit tag on a member.
  [[gnu::abi_tag("v2")]] int version() const { return 2; }
  // The control: no tag.
  int length() const { return int(s_.size()); }

  friend std::string label_raw(const Label& l);

 private:
  std::string s_;
};

// An explicit tag on a class: its name, its members' and its constructors'
// symbols carry it (`_ZN2at6TaggedB2t1C2Ei`).
struct [[gnu::abi_tag("t1")]] Tagged {
  explicit Tagged(int v) : v_(v), note_("n") {}
  int get() const { return v_; }
  int add(int d = 1) const { return v_ + d; }
  std::string note() const { return note_; }

  friend int tagged_raw(const Tagged& t);

 private:
  int v_;
  std::string note_;
};

// The library's own functions: a factory and readers of the private state,
// which call no member above, so nothing above is defined by the library.
Label* make_label(const std::string& s);
std::string label_raw(const Label& l);
int tagged_raw(const Tagged& t);

}  // namespace at
