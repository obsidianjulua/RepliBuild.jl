// What only C++ has: a `using` in a namespace, one name in two namespaces, a
// pointer to a namespace's class, and names that are not the library's own.
namespace geo {
using Real = double;                  // Julia's own name, for something else
using Scalar = Real;
using Index = int;
using Id = unsigned;
struct Shape {
    using Area = float;               // the class's own name
    Real w, h;
    Area area() const { return (Area)(w * h); }
};
using ShapePtr = Shape *;
using RealRef = double &;             // a reference is no value to hold
Scalar twice(Scalar r) { return 2 * r; }
Index next(Index i) { return i + 1; }
Id idn(Id i) { return i + 1; }
float shape_area(ShapePtr s) { return s->area(); }
void bump(RealRef r) { r += 1; }
}  // namespace geo
namespace other {
using Index = int;                    // the same type as geo's
using Id = unsigned long long;        // another
Index prev(Index i) { return i - 1; }
Id idp(Id i) { return i - 1; }
}  // namespace other
