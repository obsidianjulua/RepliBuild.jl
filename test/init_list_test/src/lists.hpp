// A library whose functions take lists of initial values (what `{a, b, c}` is
// to C++), and types that only look like one. Every function writes down what
// it received (`record()`), so a test compares values and not only a count.
#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace look {
// Named like the standard one, and no list of initial values: a pointer and a
// count nobody can ask for. The compiler says so; the name cannot.
template <class T> struct initializer_list {
    const T* first;
    std::size_t count;
};
}  // namespace look

namespace rev {
// The library's own, and a list of initial values by everything it has, with
// its words the other way round: the count first. The object says so.
template <class T> class initializer_list {
public:
    constexpr initializer_list() noexcept : size_(0), first_(nullptr) {}
    constexpr const T* begin() const noexcept { return first_; }
    constexpr const T* end() const noexcept { return first_ + size_; }
    constexpr std::size_t size() const noexcept { return size_; }
private:
    std::size_t size_;
    const T* first_;
};
}  // namespace rev

namespace il {

struct Pt {
    long x;
    double y;
};

enum Color : int { Red, Green = 5, Blue = -2 };

// Held behind a std::shared_ptr; how many are alive is counted.
class Box {
public:
    explicit Box(int v);
    ~Box();
    int value() const;
private:
    int v_;
};
long live_boxes() noexcept;
std::shared_ptr<Box> make_box(int v);
long use_count(const std::shared_ptr<Box>& b);

// A class with a layout, a copy constructor and a destructor of its own.
struct Tag {
    explicit Tag(int n);
    Tag(const Tag& o);
    ~Tag();
    int n;
    const Tag* self;       // where the object is: a copy of its bytes is caught
};
long live_tags() noexcept;
Tag make_tag(int n);

// Text whose allocator counts what is alive.
template <class T> struct Counting {
    typedef T value_type;
    Counting() noexcept {}
    template <class U> Counting(const Counting<U>&) noexcept {}
    T* allocate(std::size_t n);
    void deallocate(T* p, std::size_t n) noexcept;
};
template <class T, class U> bool operator==(const Counting<T>&, const Counting<U>&) noexcept { return true; }
template <class T, class U> bool operator!=(const Counting<T>&, const Counting<U>&) noexcept { return false; }
extern long allocations;
template <class T> T* Counting<T>::allocate(std::size_t n) { ++allocations; return static_cast<T*>(::operator new(n * sizeof(T))); }
template <class T> void Counting<T>::deallocate(T* p, std::size_t) noexcept { --allocations; ::operator delete(p); }
typedef std::basic_string<char, std::char_traits<char>, Counting<char> > Text;
long live_text() noexcept;

// What the last function received.
const char* record() noexcept;

// ── Plain elements ──────────────────────────────────────────────────────────
int take_ints(std::initializer_list<int> l);
int take_ints_ref(const std::initializer_list<int>& l);
int take_ints_rvalue(std::initializer_list<int>&& l);
int take_doubles(std::initializer_list<double> l);
int take_colors(std::initializer_list<Color> l);
int take_points(std::initializer_list<Pt> l);
int take_points_ref(const std::initializer_list<Pt>& l);
int take_flags(std::initializer_list<bool> l);
int take_bytes(std::initializer_list<unsigned char> l);
int take_pointers(std::initializer_list<const Pt*> l);
int take_reversed(rev::initializer_list<short> l);
int take_reversed_ref(const rev::initializer_list<short>& l);
int quiet(std::initializer_list<int> l) noexcept;
// Two lists, and something else between them.
int two_lists(std::initializer_list<int> a, int between, const std::initializer_list<double>& b);

// ── Elements that are objects ───────────────────────────────────────────────
int take_strings(std::initializer_list<std::string> l);
int take_strings_ref(const std::initializer_list<std::string>& l);
int take_texts(std::initializer_list<Text> l);
int take_boxes(std::initializer_list<std::shared_ptr<Box> > l);
int take_boxes_ref(const std::initializer_list<std::shared_ptr<Box> >& l);
int take_tags(std::initializer_list<Tag> l);
int throw_boxes(std::initializer_list<std::shared_ptr<Box> > l);
int throw_texts(const std::initializer_list<Text>& l);
int throw_ints(std::initializer_list<int> l);

// ── A constructor written for `{1, 2, 3}` ───────────────────────────────────
class Bag {
public:
    Bag(std::initializer_list<int> l);
    Bag(const Bag& o);
    explicit Bag(std::size_t n);
    ~Bag();
    int total() const;
    std::size_t size() const;
private:
    std::vector<int> items_;
};

// ── Overloads ───────────────────────────────────────────────────────────────
int beside_vector(std::initializer_list<int> l);
int beside_vector(const std::vector<int>& v);
int beside_array(std::initializer_list<int> l);
int beside_array(const std::array<int, 2>& a);
int beside_pointer(std::initializer_list<int> l);
int beside_pointer(const int* p);
int beside_text(std::initializer_list<int> l);
int beside_text(const char* s);
int beside_box(const std::string& name, std::initializer_list<std::shared_ptr<Box> > l);
int beside_box(const std::string& name, std::shared_ptr<Box> one);
int by_element(std::initializer_list<int> l);
int by_element(std::initializer_list<double> l);
int same_to_julia(std::initializer_list<int> l);
int same_to_julia(std::initializer_list<Color> l);
int three_ways(std::initializer_list<int> l);
int three_ways(const std::vector<int>& v);
int three_ways(const std::array<int, 2>& a);

// ── What a wrapper does not make ────────────────────────────────────────────
long take_look(look::initializer_list<long> l);
int take_nested(std::initializer_list<std::initializer_list<int> > l);
int take_nested_ref(const std::initializer_list<std::initializer_list<int> >& l);
int take_owners(std::initializer_list<std::unique_ptr<Box> > l);
int take_pairs(std::initializer_list<std::pair<const int, std::string> > l);
int take_wide(std::initializer_list<long double> l);

}  // namespace il
