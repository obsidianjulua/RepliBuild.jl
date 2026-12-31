// Classes with no constructor in the source: C++ gives each its implicit
// default constructor, and nothing in lib.cpp makes one of them.
#pragma once
#include <mutex>
#include <string>
#include <vector>

namespace ic {

// Counts what was constructed and what was ended.
struct Tally {
    Tally();
    ~Tally();
};
int live();

// concurrencpp's async_lock: cannot be copied, and has no virtual function.
class Lock {
    std::mutex m_;
    Tally tally_;
    bool held_ = false;
    int tries_ = 3;

public:
    bool try_lock();
    void unlock();
    int tries() const { return tries_; }
};

// Only its destructor is virtual.
class Named {
    std::string name_ = "fresh";

public:
    virtual ~Named();
    int size() const;
};

// clipper2's Clipper64: a virtual function, and members that need their constructors.
class Clip {
    std::vector<int> v_;
    int scale_ = 2;

public:
    virtual ~Clip() = default;
    void add(int x);
    virtual int execute() const;
    // Taken by value: the call goes through a function of the forced unit.
    virtual std::string text(std::string head) const;
    int run() const;
};

// A virtual function and no virtual destructor: Julia can implement it, and
// `delete` through a pointer to it may be the wrong one.
class Knob {
    std::string s_ = "knob";

public:
    virtual int turn();
};
int turned(Knob& k);

// An aggregate that owns memory, taken by reference.
struct Options {
    std::string name = "opt";
    int level = 7;
};
int weigh(const Options& o);

template <class T> struct Box {
    std::vector<T> items;
    int size = 5;
};
int box_size(const Box<int>& b);

// Plain data: a Julia value, never made with new.
struct Plain {
    int a;
    int b;
};
int plain_sum(const Plain& p);

// C++ gives none of these a usable default constructor.
struct Bound {             // a reference member
    int& r;
    std::string s;
    int get() const;
};
struct Shape {             // abstract
    std::string label;
    virtual ~Shape();
    virtual int sides() const = 0;
    int twice() const;
};
struct Fixed {             // declares another constructor
    std::string s;
    explicit Fixed(int n);
    int get() const;
};

}  // namespace ic
