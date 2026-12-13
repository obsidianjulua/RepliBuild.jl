// A class template that owns heap memory, instantiated only by the recipe's
// [types] templates and returned by value from its own members: the shape of
// nlohmann::basic_json's `diff`, `patch` and `flatten`. Every object counts
// itself in the library (`tow::live`), so a returned object nothing ends is a
// count that does not come back to zero. Read by
// test_template_instance_ownership_live.jl.
#pragma once
#include <cstddef>
#include <string>

namespace tow {

extern int g_made;   // objects constructed, by any constructor
extern int g_ended;  // objects destroyed

int made();
int ended();
int live();          // made() - ended()

template <class S>
class Named {
public:
    Named() : name_() { ++g_made; }
    explicit Named(const S& n) : name_(n) { ++g_made; }
    Named(const Named& o) : name_(o.name_) { ++g_made; }
    ~Named() { ++g_ended; }
    static Named make(const S& n) { return Named(n); }    // returned by value
    Named twice() const { return Named(name_ + name_); }  // returned by value
    std::size_t size() const { return name_.size(); }
private:
    S name_;
};

}  // namespace tow
