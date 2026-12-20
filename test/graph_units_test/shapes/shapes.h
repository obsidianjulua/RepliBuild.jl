#ifndef GU_SHAPES_H
#define GU_SHAPES_H

#include <cstddef>
#include <string>
#include <vector>

namespace gu {

/* The out-of-line constructor puts the class's debug info in shapes.cpp; the
   others are defined here and used nowhere in the library, as most of a large
   library's inline members are. */
class Rect {
public:
    explicit Rect(int side);
    Rect(int w, int h) : w_(w), h_(h) {}
    /* Declared and defined nowhere (ROOT's TProtoClass(TProtoClass*)): the
       unit skips it, and must not lose every other row with it. */
    Rect(const Rect *other);
    int area() const { return w_ * h_; }
    int width() const { return w_; }
    /* Out of line, with defaults the header alone knows. */
    int scaled(int k, int extra = 3) const;
    int grow(int dw, int dh = 1);

private:
    int w_, h_;
};

/* A constructor shapes.cpp defines and keeps out of the dynamic table, as a
   library built with hidden visibility keeps its own (llama.cpp): the forced
   unit keeps its row and its link makes the definition exportable. */
class Hidden {
public:
    __attribute__((visibility("hidden"))) explicit Hidden(int v);
    int value() const;
    /* A member defined out of line and kept hidden is not the library's API:
       the unit leaves it unbound (llama.cpp's 445 such members would have
       taken its C API's Julia names). */
    __attribute__((visibility("hidden"))) int doubled() const;

private:
    int v_;
};

/* An inline member that calls a member declared and defined nowhere (ROOT's
   MersenneTwisterEngine::IntRndm and IntRndm_impl): twice()'s row is skipped
   before the relink, and read()'s, beside it, stays. */
class Gauge {
public:
    explicit Gauge(int v);
    int read() const { return v_; }
    int twice() const { return 2 * read_impl(); }

private:
    int read_impl() const;
    int v_;
};

/* Static members with default arguments (ROOT's TFile::Open(path, option =
   "")), beside a static overload a pointer chooses: open("abc") is the
   first, called with its default, open(handle) the second. */
struct Handle {
    int v;
};

class Store {
public:
    explicit Store(int n);
    static int open(const char *path, int mode = 2);
    static int open(Handle *h);
    static int count(int extra = 5);

private:
    int n_;
};

/* Made on the heap from Julia: a class with its own operator new, which, as
   ROOT's TObject does, lets the constructor tell an object made with new
   from one made in place; a virtual destructor; a primary base. */
class Tagged {
public:
    explicit Tagged(int tag);
    virtual ~Tagged();
    int tag() const;

private:
    int tag_;
};

class Node : public Tagged {
public:
    static void *operator new(std::size_t n);
    static void operator delete(void *p);
    explicit Node(int v, int tag = 7);
    ~Node() override;
    bool on_heap() const;
    int value() const;
    static int live();

private:
    int v_;
    bool heap_;
};

int node_value(const Node &n);
int node_ptr_value(Node *n);

/* A class with a destructor, returned by value: the caller ends it. `alive`
   counts the ones not ended yet. */
class Label {
public:
    explicit Label(const char *s);
    Label(const Label &other);
    ~Label();
    int size() const;
    static int alive();

private:
    std::string text_;
};

Label make_label(const char *s);
/* One taken by value: a copy for the call, ended after it. */
int label_size_of(Label l);
/* The library's own Label, handed out by address. The library keeps it, so
   the build's delete (which ends a ManagedLabel Julia made) must not give the
   wrapper an owning form of it. C linkage, as llama.cpp's
   llama_model_get_vocab, whose vocabulary the model keeps. */
extern "C" const Label *gu_shared_label();

/* The standard library's string and vector, by reference and by value. */
int text_length(const std::string &s);
std::string shout(const std::string &s);
int vsum(const std::vector<int> &v);
std::vector<int> iota(int n);

/* A defaulted default constructor has no symbol of its own (Abseil's
   int128): the forced unit binds it through a whole call it writes, and
   scene, whose debug info describes Cell too, leaves that call to shapes. */
class Cell {
public:
    Cell() = default;
    constexpr Cell(long v) : v_(v) {}
    long get() const { return v_; }

private:
    long v_;
};

long cell_twice(Cell c);

/* Made with new from Julia (it has a destructor: not plain data). Its heap
   row takes what scene's Abc's takes: each library of a graph numbers its
   rows in a range of its own, or both were replibuild_new::n0(double). */
class Acc {
public:
    explicit Acc(double x);
    ~Acc();
    double get() const;

private:
    double x_;
};

/* One instance per thread. */
extern thread_local int tls_hits;
int bump_hits();

}  // namespace gu

#endif
