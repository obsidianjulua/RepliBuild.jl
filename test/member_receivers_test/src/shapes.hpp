// Fixture for test_member_receivers_live.jl: member functions of different
// classes, renamed to one Julia name per operation by the test's
// [wrap.rename]. Each class answers in its own range, so a result says which
// class's member ran: Alpha v, Beta 100 + v, Delta 1000 + v, Held 10000 + v,
// Gadget 20000 + v.
#pragma once
namespace mr {

struct Alpha {
    int v;
    int get() const noexcept;          // a plain call (`noexcept`)
    int scaled(int k) const;           // a thunk
    Alpha twice() const;               // a class returned by value, a thunk
};

struct Beta {
    int v;
    int get() const noexcept;
    int scaled(int k) const;
    Beta twice() const;
};

// Begins with an Alpha and has no `get` of its own: Alpha's members take it.
struct Gamma : Alpha {
    int w;
    int extra() const;
};

// Begins with an Alpha and has a `get` of its own, which C++ calls on it.
struct Delta : Alpha {
    int get() const noexcept;
};

// Not plain data: made with `new` (its `Managed` type), held when returned by
// value (`Owned`), and counted, so the test sees each object end.
struct Held {
    int v;
    explicit Held(int v);
    Held(const Held& o);
    ~Held();
    int get() const noexcept;
    int scaled(int k) const;
};
Held make_held(int v);
int live_held();

// Typed pointers the library hands out.
Alpha* alpha_at(int i);
Beta* beta_at(int i);
Gamma* gamma_at(int i);

}  // namespace mr

// Made by a factory and deleted by its virtual destructor: a factory class
// (at global scope, where a factory is recognised), whose method proxy calls
// the renamed member.
struct Gadget {
    int v;
    virtual ~Gadget();
    int get() const noexcept;
};
Gadget* make_gadget(int v);
