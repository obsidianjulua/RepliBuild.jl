#ifndef XB_H
#define XB_H
#include "xa.h"

// Derives from xa's classes: its layout flattens their fields, and a call
// through xa's virtual `get` on one of these must reach the override.
class Derived : public Shape {
public:
    Derived(int id, int extra);
    int get() const override;
private:
    int extra_;
};

class SubLeaf : public Leaf {
public:
    explicit SubLeaf(int v);
    int value() const override;
private:
    int w_;
};

// Embeds xa's record and points at xa's class.
struct Holder { Plain p; Shape *s; };

// None of these is noexcept: a C++ function goes to Tier 2, so the by-value
// records cross through thunks that need the owners' layouts. `spawn_`, not a
// factory prefix: the classes keep their layout structs.
int use(Shape *s, Plain p, Color c);
Plain twice(Plain p);
Shape *spawn_derived(int id, int extra);
Leaf *spawn_subleaf(int v);
Holder make_holder(int x);
Pt xb_pt(Pt p);
int mode_twice(Mode m);
int dir_ctx_sum(Dir::Ctx c);       // xa's Dir::Ctx, the only Ctx xb knows

// xa's classes by reference, through a thunk and (noexcept) a plain call, and
// by pointer where an overload set has to tell the pointers apart.
int tank_twice(const Tank &t);
int tank_peek(const Tank &t) noexcept;
int pour(const Tank *t);
int pour(const Holder *h);
int shape_twice(const Shape &s);
int name_of(const Shape *s);
int name_of(const Holder *h);
// xb binds the name xa gives Keg's owning type.
int keg_size(const Keg &k);
int ManagedKeg(int n);

#endif
