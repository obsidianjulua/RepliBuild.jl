#include "lists.hpp"

#include <sstream>
#include <stdexcept>

namespace il {

static std::string g_record;
static long g_boxes = 0;
static long g_tags = 0;
long allocations = 0;

const char* record() noexcept { return g_record.c_str(); }

template <class L, class F> static int write_down(const char* what, const L& l, F show) {
    std::ostringstream o;
    o << what;
    for (const auto& e : l) { o << ' '; show(o, e); }
    g_record = o.str();
    return static_cast<int>(l.size());
}
static void plain(std::ostringstream& o, double d) { o << d; }
static void number(std::ostringstream& o, int i) { o << i; }
static void point(std::ostringstream& o, const Pt& p) { o << p.x << ':' << p.y; }
template <class S> static void text(std::ostringstream& o, const S& s) { o << '[' << s.size() << '|' << s.c_str() << ']'; }
static void box(std::ostringstream& o, const std::shared_ptr<Box>& b) {
    if (b) o << b->value() << '#' << b.use_count(); else o << "null";
}

Box::Box(int v) : v_(v) { ++g_boxes; }
Box::~Box() { --g_boxes; }
int Box::value() const { return v_; }
long live_boxes() noexcept { return g_boxes; }
std::shared_ptr<Box> make_box(int v) { return std::make_shared<Box>(v); }
long use_count(const std::shared_ptr<Box>& b) { return b.use_count(); }

Tag::Tag(int k) : n(k), self(this) { ++g_tags; }
Tag::Tag(const Tag& o) : n(o.n), self(this) { if (o.n < 0) throw std::runtime_error("a Tag that is not copied"); ++g_tags; }
Tag::~Tag() { --g_tags; self = nullptr; }
long live_tags() noexcept { return g_tags; }
static long g_built = 0;
static long g_ended = 0;
Part::Part(int n) : n_(n), self_(this) { ++g_built; }
Part::Part(const Part& o) : n_(o.n_), self_(this) { if (o.n_ < 0) throw std::runtime_error("a Part that is not copied"); ++g_built; }
Part::~Part() { ++g_ended; self_ = nullptr; }
int Part::n() const { return n_; }
long parts_built() noexcept { return g_built; }
long parts_ended() noexcept { return g_ended; }
template <> long Slab<unsigned>::alive = 0;
long live_slabs() noexcept { return Slab<unsigned>::alive; }
Tag make_tag(int n) { return Tag(n); }
long live_text() noexcept { return allocations; }

int take_ints(std::initializer_list<int> l) { return write_down("ints", l, number); }
int take_ints_ref(const std::initializer_list<int>& l) { return write_down("ints&", l, number); }
int take_ints_rvalue(std::initializer_list<int>&& l) { return write_down("ints&&", l, number); }
int take_doubles(std::initializer_list<double> l) { return write_down("doubles", l, plain); }
int take_colors(std::initializer_list<Color> l) { return write_down("colors", l, number); }
int take_points(std::initializer_list<Pt> l) { return write_down("points", l, point); }
int take_points_ref(const std::initializer_list<Pt>& l) { return write_down("points&", l, point); }
int take_flags(std::initializer_list<bool> l) { return write_down("flags", l, number); }
int take_bytes(std::initializer_list<unsigned char> l) { return write_down("bytes", l, number); }
int take_pointers(std::initializer_list<const Pt*> l) {
    return write_down("pointers", l, [](std::ostringstream& o, const Pt* p) { if (p) point(o, *p); else o << "null"; });
}
int take_reversed(rev::initializer_list<short> l) { return write_down("reversed", l, number); }
int take_reversed_ref(const rev::initializer_list<short>& l) { return write_down("reversed&", l, number); }
int quiet(std::initializer_list<int> l) noexcept { return write_down("quiet", l, number); }
int two_lists(std::initializer_list<int> a, int between, const std::initializer_list<double>& b) {
    int n = write_down("first", a, number);
    std::string one = g_record + " " + std::to_string(between) + " ";
    n += write_down("second", b, plain);
    g_record = one + g_record;
    return n;
}

int take_strings(std::initializer_list<std::string> l) { return write_down("strings", l, text<std::string>); }
int take_strings_ref(const std::initializer_list<std::string>& l) { return write_down("strings&", l, text<std::string>); }
int take_texts(std::initializer_list<Text> l) { return write_down("texts", l, text<Text>); }
int take_boxes(std::initializer_list<std::shared_ptr<Box> > l) { return write_down("boxes", l, box); }
int take_boxes_ref(const std::initializer_list<std::shared_ptr<Box> >& l) { return write_down("boxes&", l, box); }
int take_tags(std::initializer_list<Tag> l) {
    return write_down("tags", l, [](std::ostringstream& o, const Tag& t) { o << t.n << (t.self == &t ? "" : "?"); });
}
int throw_boxes(std::initializer_list<std::shared_ptr<Box> > l) {
    write_down("boxes", l, box);
    throw std::runtime_error("no boxes");
}
int throw_texts(const std::initializer_list<Text>& l) {
    write_down("texts", l, text<Text>);
    throw std::runtime_error("no texts");
}
int throw_ints(std::initializer_list<int> l) {
    write_down("ints", l, number);
    throw std::runtime_error("no ints");
}

static void part(std::ostringstream& o, const Part& p) { o << p.n() << (p.in_place() ? "" : "?"); }
int take_parts(std::initializer_list<Part> l) { return write_down("parts", l, part); }
int take_parts_ref(const std::initializer_list<Part>& l) { return write_down("parts&", l, part); }
int throw_parts(std::initializer_list<Part> l) {
    write_down("parts", l, part);
    throw std::runtime_error("no parts");
}
int take_slabs(std::initializer_list<Slab<unsigned> > l) {
    return write_down("slabs", l, [](std::ostringstream& o, const Slab<unsigned>& s) { o << s.value(); });
}

template <class F> struct Row {
    F show;
    template <class L> void operator()(std::ostringstream& o, const L& l) const {
        o << '(';
        bool first = true;
        for (const auto& e : l) { if (!first) o << ' '; first = false; show(o, e); }
        o << ')';
    }
};
template <class F> static Row<F> row(F f) { return Row<F>{f}; }
template <class T> static void complexnum(std::ostringstream& o, const std::complex<T>& c) { o << c.real() << '+' << c.imag() << 'i'; }
int take_nested(std::initializer_list<std::initializer_list<int> > l) { return write_down("nested", l, row(number)); }
int take_nested_ref(const std::initializer_list<std::initializer_list<int> >& l) { return write_down("nested&", l, row(number)); }
int take_deep(std::initializer_list<std::initializer_list<std::initializer_list<float> > > l) {
    return write_down("deep", l, row(row(plain)));
}
int take_nested_texts(std::initializer_list<std::initializer_list<Text> > l) { return write_down("texts", l, row(text<Text>)); }
int take_nested_parts(const std::initializer_list<std::initializer_list<Part> >& l) { return write_down("parts", l, row(part)); }
int throw_nested_parts(std::initializer_list<std::initializer_list<Part> > l) {
    write_down("parts", l, row(part));
    throw std::runtime_error("no parts");
}
int take_complex(std::initializer_list<std::complex<double> > l) { return write_down("complex", l, complexnum<double>); }
int take_nested_complex(const std::initializer_list<std::initializer_list<std::complex<float> > >& l) {
    return write_down("complex", l, row(complexnum<float>));
}

Bag::Bag(std::initializer_list<int> l) : items_(l) {}
Bag::Bag(const Bag& o) : items_(o.items_) {}
Bag::Bag(std::size_t n) : items_(n, 1) {}
Bag::~Bag() {}
int Bag::total() const { int t = 0; for (int i : items_) t += i; return t; }
std::size_t Bag::size() const { return items_.size(); }

int beside_vector(std::initializer_list<int> l) { return 100 + write_down("list", l, number); }
int beside_vector(const std::vector<int>& v) { return 200 + write_down("vector", v, number); }
int beside_array(std::initializer_list<int> l) { return 100 + write_down("list", l, number); }
int beside_array(const std::array<int, 2>& a) { return 300 + write_down("array", a, number); }
int beside_pointer(std::initializer_list<int> l) { return 100 + write_down("list", l, number); }
int beside_pointer(const int* p) { return 400 + (p ? *p : 0); }
int beside_text(std::initializer_list<int> l) { return 100 + write_down("list", l, number); }
int beside_text(const char* s) { return 500 + (s ? s[0] : 0); }
int beside_box(const std::string& name, std::initializer_list<std::shared_ptr<Box> > l) {
    return 100 + write_down(name.c_str(), l, box);
}
int beside_box(const std::string& name, std::shared_ptr<Box> one) {
    g_record = name;
    return 600 + one->value();
}
int by_element(std::initializer_list<int> l) { return 100 + write_down("ints", l, number); }
int by_element(std::initializer_list<double> l) { return 700 + write_down("doubles", l, plain); }
int same_to_julia(std::initializer_list<int> l) { return 100 + write_down("ints", l, number); }
int same_to_julia(std::initializer_list<Color> l) { return 800 + write_down("colors", l, number); }
int three_ways(std::initializer_list<int> l) { return 100 + write_down("list", l, number); }
int three_ways(const std::vector<int>& v) { return 200 + write_down("vector", v, number); }
int three_ways(const std::array<int, 2>& a) { return 300 + write_down("array", a, number); }

long take_look(look::initializer_list<long> l) {
    long t = 0;
    for (std::size_t i = 0; i < l.count; ++i) t += l.first[i];
    return t;
}
int by_depth(std::initializer_list<int> l) { return 100 + write_down("flat", l, number); }
int by_depth(std::initializer_list<std::initializer_list<int> > l) { return 900 + write_down("nested", l, row(number)); }
int beside_rows(std::initializer_list<std::initializer_list<int> > l) { return 100 + write_down("list", l, row(number)); }
int beside_rows(const std::vector<std::vector<int> >& v) { return 200 + write_down("vector", v, row(number)); }
int take_seats(std::initializer_list<Seat> l) { return static_cast<int>(l.size()); }
int take_nested_seats(std::initializer_list<std::initializer_list<Seat> > l) { return static_cast<int>(l.size()); }
Vault::Secret::Secret(const Secret& o) : n(o.n) {}
Vault::Secret::~Secret() {}
int Vault::take_secrets(std::initializer_list<Secret> l) { return static_cast<int>(l.size()); }
int take_owners(std::initializer_list<std::unique_ptr<Box> > l) { return static_cast<int>(l.size()); }
int take_pairs(std::initializer_list<std::pair<const int, std::string> > l) { return static_cast<int>(l.size()); }
int take_wide(std::initializer_list<long double> l) { return static_cast<int>(l.size()); }

}  // namespace il
