#include "vr.h"
#include <stdexcept>

namespace vr {

Shape::Shape(int i) : id(i) {}
Shape::~Shape() = default;
std::string Shape::name() const { return "shape"; }
Pair Shape::bounds() const { return Pair{0.0, 0.0}; }
Quad Shape::corners() const { return Quad{{0.0, 0.0, 0.0, 0.0}}; }
double Shape::scaled(Pair p, double k) const { return 0.0 * (p.lo + p.hi) * k; }
std::string Shape::risky(int n) const { return "base " + std::to_string(n); }
int Shape::sides() const { return -1; }
std::string Shape::label() const { return "shape #" + std::to_string(id); }

Square::Square(double s) : Shape(4), side(s) {}
// Longer than a short string's buffer, so the object owns heap memory.
std::string Square::name() const { return "square, a shape with four equal sides"; }
Pair Square::bounds() const { return Pair{0.0, side}; }
Quad Square::corners() const { return Quad{{0.0, side, side * side, -side}}; }
double Square::scaled(Pair p, double k) const { return (p.lo + p.hi) * k; }
std::string Square::risky(int n) const {
    if (n < 0) throw std::runtime_error("square refuses a negative count");
    return "square " + std::to_string(n);
}
std::string Square::kind() const { return "polygon"; }
int Square::sides() const { return 4; }

Circle::Circle(double radius) : Shape(9), r(radius) {}
std::string Circle::name() const { return "circle"; }
Pair Circle::bounds() const { return Pair{-r, r}; }
double Circle::scaled(Pair p, double k) const { return (p.hi - p.lo) * k * r; }
std::string Circle::kind() const { return "round"; }
int Circle::sides() const { return 0; }

Pair PairHolder::get() const { return Pair{5.0, 6.0}; }

Shape* make_shape(int kind) {
    if (kind == 0) return new Square(2.0);
    return new Circle(3.0);
}
void drop_shape(Shape* s) { delete s; }
Holder<Pair>* make_holder() { return new PairHolder(); }
void drop_holder(Holder<Pair>* h) { delete h; }

std::string cpp_name(const Shape* s) { return s->name(); }
Pair cpp_bounds(const Shape* s) { return s->bounds(); }
double cpp_corner(const Shape* s, int i) { return s->corners().v[i]; }
double cpp_scaled(const Shape* s, double lo, double hi, double k) { return s->scaled(Pair{lo, hi}, k); }
std::string cpp_kind(const Shape* s) { return s->kind(); }
int cpp_sides(const Shape* s) { return s->sides(); }
double cpp_holder_lo(const Holder<Pair>* h) { return h->get().lo; }

}  // namespace vr
