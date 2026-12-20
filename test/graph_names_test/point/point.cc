// The library defines the class its target is named after (Abseil's
// status and absl::Status).
namespace gn {
class Point {
 public:
  explicit Point(int x);
  int x() const;

 private:
  int x_;
};
Point::Point(int x) : x_(x) {}
int Point::x() const { return x_; }
int point_x(const Point& p) { return p.x(); }
}  // namespace gn
