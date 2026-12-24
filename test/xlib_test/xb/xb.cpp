#include "xb.h"

Derived::Derived(int id, int extra) : Shape(id), extra_(extra) {}
int Derived::get() const { return id_ * 10 + extra_; }

SubLeaf::SubLeaf(int v) : Leaf(v), w_(v * 2) {}
int SubLeaf::value() const { return v_ + w_ + 1000; }

int use(Shape *s, Plain p, Color c) { return s->get() + p.x + static_cast<int>(p.y) + static_cast<int>(c); }
Plain twice(Plain p) { Plain q = { p.x * 2, p.y * 2 }; return q; }
Shape *spawn_derived(int id, int extra) { return new Derived(id, extra); }
Leaf *spawn_subleaf(int v) { return new SubLeaf(v); }
Holder make_holder(int x) { Holder h = { { x, x * 0.5 }, nullptr }; return h; }
Pt xb_pt(Pt p) { Pt q = { p.a * 3, p.b * 3 }; return q; }
int mode_twice(Mode m) { return static_cast<int>(m) * 2; }
int dir_ctx_sum(Dir::Ctx c) { return c.depth * 100 + c.id; }

int tank_twice(const Tank &t) { return 2 * t.level(); }
int tank_peek(const Tank &t) noexcept { return t.level(); }
int pour(const Tank *t) { return t->level() + 100; }
int pour(const Holder *h) { return h->p.x + 200; }
int shape_twice(const Shape &s) { return 2 * s.get(); }
int name_of(const Shape *s) { return s->id() + 300; }
int name_of(const Holder *h) { return h->p.x + 400; }
int keg_size(const Keg &k) { return k.size(); }
int ManagedKeg(int n) { return n + 1; }
