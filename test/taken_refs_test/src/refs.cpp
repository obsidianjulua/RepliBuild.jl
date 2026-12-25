#include "refs.hpp"
#include <stdexcept>

namespace tr {

static int live_ = 0;
Box::Box(int v) : v(v) { ++live_; }
Box::~Box() { --live_; }
int Box::get() const { return v; }
int Box::get(const Box& b) { return 5000 + b.v; }
Other::Other(int w) : w(w) {}
Other::~Other() {}
Tile::Tile(int t) : Shape{t * 10}, Named{t * 100}, t(t) {}
Tile::~Tile() {}
Handle::Handle(int v) : p_(new Box(v)) {}
Handle::Handle(const Handle& o) : p_(new Box(o.p_->v)) {}
Handle::~Handle() { delete p_; }
Box* Handle::operator->() const { return p_; }

std::shared_ptr<Box> make_box(int v) { return std::make_shared<Box>(v); }
std::unique_ptr<Box> make_unique_box(int v) { return std::unique_ptr<Box>(new Box(v)); }
std::shared_ptr<Box> make_empty() { return nullptr; }
std::shared_ptr<Other> make_other(int w) { return std::make_shared<Other>(w); }
std::shared_ptr<Tile> make_tile(int t) { return std::make_shared<Tile>(t); }
Handle make_handle(int v) { return Handle(v); }
Box box_value(int v) { return Box(v); }
int live() { return live_; }

int read(const Box& b) { return b.v; }
int read_quick(const Box& b) noexcept { return b.v; }
int bump(Box& b) { return ++b.v; }
int bump_quick(Box& b) noexcept { return ++b.v; }
int read_sides(const Shape& s) { return s.sides; }
int read_name(const Named& n) { return n.name; }
int read_name_quick(const Named& n) noexcept { return n.name; }
int same(const Box& a, const Box& b) { return &a == &b; }

int with(const Box& b, int n) { return 1000 + b.v + n; }
int with(const Box& b, double x) { return 2000 + b.v + static_cast<int>(x); }
int beside_number(const Box& b) { return 1000 + b.v; }
int beside_number(int n) { return 2000 + n; }
int beside_lone(const Box& b) { return 1000 + b.v; }
int beside_lone(const Lone& l) { return 2000 + l.z; }
int beside_other(const Box& b) { return 1000 + b.v; }
int beside_other(const Other& o) { return 2000 + o.w; }
int beside_pointer(const Other* o) { return 1000 + o->w; }
int beside_pointer(const Box& b) { return 2000 + b.v; }
int beside_smart(const std::shared_ptr<Box>& p) { return 1000 + static_cast<int>(p.use_count()); }
int beside_smart(const Box& b) { return 2000 + b.v; }
int beside_rvalue(Box&& b, const Lone* l) { return 1000 + b.v + (l ? l->z : 0); }
int beside_rvalue(const Box& b, int n) { return 2000 + b.v + n; }

std::string text_of(const std::ostringstream& s) { return s.str(); }
int put(std::ostringstream& s, int x) { s << "p" << x; return static_cast<int>(s.str().size()); }
int put_to(std::ostringstream* s, int x) { *s << "t" << x; return static_cast<int>(s->str().size()); }
int put_quick(std::ostringstream* s, int x) noexcept { *s << "q" << x; return static_cast<int>(s->str().size()); }
int put_base_quick(std::ostream* s, int x) noexcept { *s << "b" << x; return x; }
void put_then_throw(std::ostringstream& s) { s << "lost"; throw std::runtime_error("after writing"); }
std::ostringstream& chain(std::ostringstream& s, int x) { s << x << ";"; return s; }
int next(std::istringstream& s) { int v = -1; s >> v; return v; }
int next_of(std::istringstream* s) { int v = -1; *s >> v; return v; }
std::string all_of(const std::istringstream& s) { return s.str(); }
int base_put(std::ostream& s, int x) { s << "o" << x; return x; }
int out(std::ostream& s) { s << "base"; return 1000; }
int out(std::ostringstream& s) { s << "own"; return 2000; }
int which(std::ostringstream& s) { s << "out"; return 1000; }
int which(std::istringstream& s) { return 2000 + next(s); }
int load(const char* text) { return 1000 + static_cast<int>(std::char_traits<char>::length(text)); }
int load(std::istringstream& s) { return 2000 + next(s); }
Log::Log(std::ostringstream& s) : s(s) {}
Log::~Log() {}
void Log::say(int x) { s << "say " << x << ";"; }

}  // namespace tr
