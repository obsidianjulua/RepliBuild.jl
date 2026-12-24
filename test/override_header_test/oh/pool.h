// Declares meter; its virtual function is defined in pool-inl.h.
#pragma once
namespace oh {
struct meter {
  virtual ~meter() = default;
  virtual int read(policy p) const;   // `policy` comes from front.h
};
int metered(const meter& m);
}  // namespace oh
