// Objects the library hands out as pointers to a base class, which the caller
// ends with `delete p` (leveldb's DB::Open and NewIterator, 2026-12-31). The
// classes the objects are of are in db.cpp, where a caller cannot name them.
#pragma once
#include <cstddef>

namespace db {

// What has been ended since `take_log`, in order: "~Big ~Part ~Node free".
const char* take_log();
long made();      // objects handed out as base pointers
long ended();     // destructor bodies of those objects' own classes
long parts();     // Part objects alive: each such object owns one

// Counts what its storage does, and says so in the log.
struct Counted {
    static void* operator new(std::size_t n);
    static void operator delete(void* p);
};
void give_back(void* p);        // the storage of an object that was only destroyed

// Abstract, with a virtual destructor.
struct Store : Counted {
    virtual ~Store();
    virtual int size() const = 0;
};
Store* open_store();            // a FileStore
int store_size(const Store* s);

// Not abstract: an object may be a Node, or of a class derived from it.
struct Node : Counted {
    explicit Node(int id);
    virtual ~Node();
    virtual int id() const;
    int id_;
};
Node* open_node();              // a Big
Node* plain_node();             // a Node
Node* cpp_same(Node* n);        // n, which is still its caller's

// A second base: a `Right*` is not the object's address.
struct Left { virtual ~Left(); int l = 1; };
struct Right { virtual ~Right(); virtual int r() const; int rv = 2; };
Right* open_right();            // a Both

// A virtual base, whose object's address only the vtable knows.
struct Top { virtual ~Top(); virtual int top() const; int t = 3; };
Top* open_top();                // a Bottom

// A protected destructor: C++ lets no caller write `delete p`.
struct Shared : Counted {
    virtual int count() const;
    int n = 1;
protected:
    virtual ~Shared();
};
Shared* open_shared();          // a SharedBig

struct Held : Counted {          // the same, abstract
    virtual int refs() const = 0;
protected:
    virtual ~Held();
};
Held* open_held();              // a HeldBig

// A private destructor, which only the class's own function runs.
struct Locked : Counted {
    static Locked* open();      // a Locked: nothing derives from it
    int key() const;
    static void shut(Locked* k);
private:
    Locked();
    virtual ~Locked();
};

// The library ends these itself.
struct Handle : Counted {
    virtual ~Handle();
    virtual int fd() const = 0;
};
Handle* open_handle();          // a FileHandle
void destroy_handle(Handle* h);

// No virtual destructor: `delete p` runs this one, whatever the object is.
struct Loose : Counted {
    explicit Loose(int v);
    ~Loose();
    int v_;
};
Loose* open_loose();

// One class, a function that makes it and nothing derived: a factory struct.
struct Rect : Counted {
    Rect(double w, double h);
    virtual ~Rect();
    virtual double area() const;
    double w_, h_;
};
// Declared here and defined in db.cpp: nothing outside can name a destructor.
struct Hidden;
Hidden* open_hidden();          // a Hidden
struct HiddenAbs;
HiddenAbs* open_hidden_abs();   // a HiddenAbsImpl
void drop_hidden_abs(HiddenAbs* h);

}  // namespace db

db::Rect* make_rect(double w, double h);
extern "C" db::Node* c_open_node();     // open_node(), whose wrapper has a `_safe` twin
