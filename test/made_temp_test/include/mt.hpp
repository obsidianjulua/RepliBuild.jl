// Classes taken by value whose copy constructor is implicit and that nothing
// in the library copies: built at -O2, the library has their destructor (a
// global of each is destroyed at exit) and no copy constructor, the shape of
// tinygltf's `URICallbacks`. Every `Counted` counts itself in the library, so
// a temporary nothing ends, or one made twice, shows in the counts. Read by
// test_unemitted_copy_live.jl.
#pragma once
#include <functional>
#include <string>

namespace mt {

extern int g_made;    // Counted objects constructed, by any constructor
extern int g_ended;   // Counted objects destroyed
extern int g_copied;  // ...of them by the copy constructor

int made();
int ended();
int copied();
int live();           // made() - ended()

struct Counted {
    int n;
    Counted() : n(0) { ++g_made; }
    explicit Counted(int v) : n(v) { ++g_made; }
    Counted(const Counted& o) : n(o.n) { ++g_made; ++g_copied; }
    Counted(Counted&& o) noexcept : n(o.n) { ++g_made; }
    Counted& operator=(const Counted& o) { n = o.n; return *this; }
    Counted& operator=(Counted&& o) noexcept { n = o.n; return *this; }
    ~Counted() { ++g_ended; }
};

// Implicit copy and move constructors and destructor, none of them trivial.
struct Cb {
    std::function<int(int)> f;
    Counted c;
};

struct Label {
    std::string text;
    Counted c;
    int v;
};

Cb make_cb(int k);                       // f(x) = k * x
Label make_label(int v, const char* text);

int run_cb(Cb c, int x);                 // c.f(x), or -1 for an empty f
int label_sum(Label l);                  // l.v + l.text.size() + l.c.n
bool keep_cb(Cb c);                      // moved into a global, as tinygltf keeps its callbacks
int call_kept(int x);

}  // namespace mt
