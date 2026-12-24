#include "hq/ring.h"
#include "hq/tail.h"
namespace hq {
box::box() : r(4) {}
int box::size() const { return static_cast<int>(r.size()); }
int tray_size(const tray& t) { return static_cast<int>(t.r.size()); }
int gauge_level(const gauge& g) { return g.level; }
int peek(const shared& s) { return s.get(); }
}  // namespace hq
