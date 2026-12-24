// Declares pool; its out-of-class members are in pool-inl.h, which the library
// compiles once (RP_INLINE is empty) unless RP_HEADER_ONLY is set: spdlog's
// SPDLOG_COMPILED_LIB / SPDLOG_INLINE split.
#pragma once
#include <vector>
#ifdef RP_SELF_CONTAINED
#include "rp/policy.h"
#endif
namespace rp {
struct counter {
  int n = 0;
  int value() const { return n; }
  void bump() { ++n; }
};
class pool {
 public:
  explicit pool(int n);
  ~pool();
  int post(int v, policy p);   // `policy` comes from front.h
  counter& stats() { return stats_; }
 private:
  std::vector<int> q_;
  counter stats_;
};
counter make_counter(int n);
}  // namespace rp
#ifdef RP_HEADER_ONLY
#include "rp/pool-inl.h"
#endif
