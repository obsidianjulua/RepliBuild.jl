// What only C++ has: a typedef and a `using` in a namespace, of a template's
// instance, and one inside a class, which is that class's own.
namespace geo {
template <class T> struct Point { T x, y; };
typedef Point<double> PointD;
using Point2i = Point<int>;
struct Shape {
    typedef Point<double> corner_t;
    corner_t at;
    double area() const { return at.x * at.y; }
};
PointD point_make(double x, double y) { return PointD{x, y}; }
int point_sum(const Point2i &p) { return p.x + p.y; }
double shape_area(const Shape &s) { return s.area(); }
}  // namespace geo
