// Compiles only after ring.h, which declares `mode`: a header the include
// block compiles must not be blamed for a row's error.
#pragma once
namespace hq {
struct gauge {
  explicit gauge(int l) : level(l) {}
  int read(mode m) const { return m == mode::doubled ? 2 * level : level; }
  int level;
};
}  // namespace hq
