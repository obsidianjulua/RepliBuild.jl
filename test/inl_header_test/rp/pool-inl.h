#pragma once
#ifndef RP_HEADER_ONLY
#include "rp/pool.h"
#define RP_INLINE
#else
#define RP_INLINE inline
#endif
namespace rp {
RP_INLINE pool::pool(int n) { q_.reserve(n); }
RP_INLINE pool::~pool() {}
RP_INLINE int pool::post(int v, policy p) {
  if (p == policy::drop) return -1;
  q_.push_back(v);
  stats_.bump();
  return static_cast<int>(q_.size());
}
}  // namespace rp
