#include "pointee.hpp"

namespace sp {

static int live = 0;

Base::Base(int t) : tag(t) {}
int Base::base_tag() const { return tag; }
Second::Second(int s) : second(s) {}
int Second::second_value() const { return second; }

Box::Box(int v) : Base(v * 10), Second(v * 100), v(v) { ++live; }
Box::~Box() { --live; }
int Box::get() const { return v; }
int Box::add(int d) { v += d; return v; }
int Box::get_quick() const noexcept { return v; }

Other::Other(int w) : w(w) {}
Other::~Other() {}
int Other::get() const { return w; }

std::shared_ptr<Box> make_shared_box(int v) { return std::make_shared<Box>(v); }
std::unique_ptr<Box> make_unique_box(int v) { return std::unique_ptr<Box>(new Box(v)); }
std::shared_ptr<Box> make_empty_box() { return std::shared_ptr<Box>(); }
Box make_box_value(int v) { return Box(v); }

int read_box(const Box* b) { return b ? b->v : -1; }
int read_box_ref(const Box& b) { return b.v; }
int read_base(const Base* b) { return b ? b->tag : -1; }
int read_other(const Other* o) { return o ? o->w : -1; }
long use_count(const std::shared_ptr<Box>& p) { return p.use_count(); }
int live_boxes() { return live; }

}  // namespace sp
