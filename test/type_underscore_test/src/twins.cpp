// The C file as C++, and what only C++ has: classes with members, a template
// over each twin, a scoped enum's enumerators.
#include "twins.c"

namespace tw {
struct Cell { double v; double get() const; };
struct Cell_ { int a, b, c; int get() const; };
double Cell::get() const { return v; }
int Cell_::get() const { return a * 100 + b * 10 + c; }

template <class T> struct Box { T item; int tag; };
Box<pt_s> box_out(double d) { Box<pt_s> b; b.item.d = d; b.tag = 1; return b; }
Box<pt__s> box_in(int k) { Box<pt__s> b; b.item = pt_make_in(k, k + 1, k + 2); b.tag = 2; return b; }
int box_tag(const Box<pt__s> &b) { return b.item.k * 10 + b.tag; }

enum class Kind { null_ = 2, text = 3 };
enum class Other { null = 40, word = 50 };
int kinds(Kind a, Other b) { return (int)a * 100 + (int)b; }
}
