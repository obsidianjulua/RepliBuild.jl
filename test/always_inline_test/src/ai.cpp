#include "ai.h"
namespace ai {
float use(const V &v, const W &w) { return v.sum() + w.x + w.y; }
static int same(const Q &a, const Q &b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }
int same_q(const Q &q, float ax, float ay, float az, float angle) { return same(q, Q(V(ax, ay, az), angle)); }
int same_q_scaled(const Q &q, float s) { return same(q, Q(s)); }
Abs::~Abs() = default;
int abs_get(const Abs *a) { return a->get() + a->k; }
}  // namespace ai
