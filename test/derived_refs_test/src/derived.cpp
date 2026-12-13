#include "derived.hpp"

namespace dr {

Shape::~Shape() {}
Circle::Circle(int r) : r(r) {}
Circle::~Circle() {}
int Circle::id() const { return 100 + r; }
Square::Square(int side) : side(side) {}
Square::~Square() {}
int Square::id() const { return 200 + side; }
Item::Item() { name = "item"; }

int read_id(const Shape& s) { return s.id(); }
int read_id_fast(const Shape& s) noexcept { return s.id(); }
void set_tag(Shape& s, int t) { s.tag = t; }
int get_tag(const Shape& s) noexcept { return s.tag; }
int count_of(const Counted& c) { return c.count; }
int count_of_fast(const Counted& c) noexcept { return c.count; }
int vvalue(const VBase& b) { return b.v; }

int kind(const Shape&) { return 1; }
int kind(const Counted&) { return 2; }

int touch(const Shape&) { return 10; }
int touch(Circle*) { return 20; }

Circle* make_circle(int r) { return new Circle(r); }
Square* make_square(int side) { return new Square(side); }
Shape* make_shape(int r) { return new Circle(r); }
Item make_item(int n) { Item i; i.count = n; return i; }
Item* new_item(int n) { Item* i = new Item(); i->count = n; return i; }
Both* make_both() { return new Both(); }
Left* make_left() { Left* l = new Left(); l->v = 9; return l; }
Unrelated* make_unrelated() { return new Unrelated(); }
std::shared_ptr<Circle> share_circle(int r) { return std::make_shared<Circle>(r); }

}  // namespace dr

Gizmo::Gizmo(int v) : v(v) {}
Gizmo::~Gizmo() {}
int Gizmo::id() const { return 300 + v; }
Gizmo* make_gizmo(int v) { return new Gizmo(v); }
