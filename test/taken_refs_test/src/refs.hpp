// References that take more than the class's own objects: a class behind a
// smart pointer, and a string stream by its own class. Read by
// test_taken_refs_live.jl.
#pragma once
#include <memory>
#include <sstream>
#include <string>

namespace tr {

// No class derives from it: its references are typed.
struct Box {
    int v;
    explicit Box(int v);
    ~Box();
    int get() const;
    static int get(const Box& b);              // beside the member of its name
};
struct Other { int w; explicit Other(int w); ~Other(); };
struct Lone { int z; };                        // no smart pointer to one

// Two bases, the second not at the start of the object.
struct Shape { int sides; };
struct Named { int name; };
struct Tile : Shape, Named { int t; explicit Tile(int t); ~Tile(); };

// A library's own smart pointer.
class Handle {
    Box* p_;
public:
    explicit Handle(int v);
    Handle(const Handle& o);
    ~Handle();
    Box* operator->() const;
};

std::shared_ptr<Box> make_box(int v);
std::unique_ptr<Box> make_unique_box(int v);
std::shared_ptr<Box> make_empty();
std::shared_ptr<Other> make_other(int w);
std::shared_ptr<Tile> make_tile(int t);
Handle make_handle(int v);
Box box_value(int v);
int live();

int read(const Box& b);
int read_quick(const Box& b) noexcept;         // a plain call
int bump(Box& b);
int bump_quick(Box& b) noexcept;
int read_sides(const Shape& s);
int read_name(const Named& n);
int read_name_quick(const Named& n) noexcept;
int same(const Box& a, const Box& b);

// Overloads: 1000 is the first of each pair, 2000 the second.
int with(const Box& b, int n);
int with(const Box& b, double x);
int beside_number(const Box& b);
int beside_number(int n);
int beside_lone(const Box& b);
int beside_lone(const Lone& l);
int beside_other(const Box& b);
int beside_other(const Other& o);
int beside_pointer(const Other* o);
int beside_pointer(const Box& b);
int beside_smart(const std::shared_ptr<Box>& p);
int beside_smart(const Box& b);
int beside_rvalue(Box&& b, const Lone* l);
int beside_rvalue(const Box& b, int n);

// ── String streams, by their own class ──
std::string text_of(const std::ostringstream& s);
int put(std::ostringstream& s, int x);
int put_to(std::ostringstream* s, int x);
int put_quick(std::ostringstream* s, int x) noexcept;      // plain calls
int put_base_quick(std::ostream* s, int x) noexcept;
void put_then_throw(std::ostringstream& s);
std::ostringstream& chain(std::ostringstream& s, int x);
int next(std::istringstream& s);
int next_of(std::istringstream* s);
std::string all_of(const std::istringstream& s);
int base_put(std::ostream& s, int x);
int out(std::ostream& s);
int out(std::ostringstream& s);
int which(std::ostringstream& s);
int which(std::istringstream& s);
int load(const char* text);
int load(std::istringstream& s);

struct Log { std::ostringstream& s; explicit Log(std::ostringstream& s); ~Log(); void say(int x); };

}  // namespace tr
