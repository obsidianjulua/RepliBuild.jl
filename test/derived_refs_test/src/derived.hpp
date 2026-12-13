// Fixture for test_derived_refs_live.jl: functions that take a reference to a
// base class, called from Julia with objects of derived classes. Each class
// answers in its own range (Circle 100 + r, Square 200 + side, Gizmo 300 + v),
// so a value says which object C++ read; `count_of` reads the second base of
// an `Item`, 32 bytes into it, so a value says whether the address was moved.
#pragma once
#include <memory>
#include <string>

namespace dr {

// A base with two derived classes, each beginning with it.
struct Shape {
    int tag = 1;
    virtual ~Shape();
    virtual int id() const = 0;
};
struct Circle : Shape {
    int r;
    explicit Circle(int r);
    ~Circle() override;
    int id() const override;
};
struct Square : Shape {
    int side;
    explicit Square(int side);
    ~Square() override;
    int id() const override;
};

// A class with two bases, the second 32 bytes in. Its std::string makes it a
// type C++ will not copy bytewise, so a by-value return is held (`Owned`).
struct Named { std::string name; };
struct Counted { int count = 0; };
struct Item : Named, Counted { Item(); };

// The same base twice: C++ does not convert an `Both` to a `Counted`.
struct LeftCount : Counted { int l = 0; };
struct RightCount : Counted { int r = 0; };
struct Both : LeftCount, RightCount { };

// A virtual base: where it is in an object is read from the object.
struct VBase { int v = 7; };
struct Left : virtual VBase { int l = 1; };

struct Unrelated { int x = 5; };

int read_id(const Shape& s);                 // const Base&, through a thunk
int read_id_fast(const Shape& s) noexcept;   // const Base&, a plain call
void set_tag(Shape& s, int t);               // Base&
int get_tag(const Shape& s) noexcept;
int count_of(const Counted& c);              // the second base, through a thunk
int count_of_fast(const Counted& c) noexcept;// ... and a plain call
int vvalue(const VBase& b);                  // a virtual base

// An overload set that disagrees at the reference position.
int kind(const Shape& s);                    // 1
int kind(const Counted& c);                  // 2

// A reference beside a pointer to a derived class: the reference keeps what
// it took (`touch(Ptr{Circle})` is the pointer's, as before).
int touch(const Shape& s);                   // 10
int touch(Circle* c);                        // 20

Circle* make_circle(int r);
Square* make_square(int side);
Shape* make_shape(int r);                    // a Circle, typed as its base
Item make_item(int n);                       // by value: held
Item* new_item(int n);
Both* make_both();
Left* make_left();
Unrelated* make_unrelated();
std::shared_ptr<Circle> share_circle(int r); // a smart pointer to a derived class

}  // namespace dr

// Made by a factory and deleted by its virtual destructor: a factory class
// (at global scope, where a factory is recognised) derived from dr::Shape.
struct Gizmo : dr::Shape {
    int v;
    explicit Gizmo(int v);
    ~Gizmo() override;
    int id() const override;
};
Gizmo* make_gizmo(int v);
