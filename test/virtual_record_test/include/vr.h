#pragma once
// Virtual member functions whose signature a vtable call in a thunk does not
// carry (a record by value, either way), called from Julia through a pointer
// to the base class. Each has an override, so a call that runs the base
// class's version gives a different answer than C++. See
// test_virtual_record_dispatch_live.jl.
#include <string>

namespace vr {

struct Pair { double lo; double hi; };     // 16 bytes: by value in two registers
struct Quad { double v[4]; };              // 32 bytes: returned through a hidden pointer

class Shape {
public:
    explicit Shape(int id);
    virtual ~Shape();
    virtual std::string name() const;                  // a class by value
    virtual Pair bounds() const;                       // a small record by value
    virtual Quad corners() const;                      // a record through a hidden pointer
    virtual double scaled(Pair p, double k) const;     // a record taken by value
    virtual std::string risky(int n) const;            // throws in one override
    virtual std::string kind() const = 0;              // pure, a class by value
    virtual int sides() const;                         // scalars: a vtable call already
    std::string label() const;                         // not virtual
    int id;
};

class Square : public Shape {
public:
    explicit Square(double side);
    std::string name() const override;
    Pair bounds() const override;
    Quad corners() const override;
    double scaled(Pair p, double k) const override;
    std::string risky(int n) const override;
    std::string kind() const override;
    int sides() const override;
    double side;
};

class Circle : public Shape {
public:
    explicit Circle(double r);
    std::string name() const override;
    Pair bounds() const override;
    double scaled(Pair p, double k) const override;
    std::string kind() const override;
    int sides() const override;
    double r;
};

// A class template's member: left to the call by symbol, and the wrap says so.
template <class T> class Holder {
public:
    virtual ~Holder() {}
    virtual T get() const { return T{0.0, 0.0}; }
};
class PairHolder : public Holder<Pair> {
public:
    Pair get() const override;
};

// 0 a Square of side 2, 1 a Circle of radius 3; handed out as the base.
Shape* make_shape(int kind);
void drop_shape(Shape* s);
Holder<Pair>* make_holder();
void drop_holder(Holder<Pair>* h);

// What C++ answers, each a call through the vtable made in C++.
std::string cpp_name(const Shape* s);
Pair cpp_bounds(const Shape* s);
double cpp_corner(const Shape* s, int i);
double cpp_scaled(const Shape* s, double lo, double hi, double k);
std::string cpp_kind(const Shape* s);
int cpp_sides(const Shape* s);
double cpp_holder_lo(const Holder<Pair>* h);

}  // namespace vr
