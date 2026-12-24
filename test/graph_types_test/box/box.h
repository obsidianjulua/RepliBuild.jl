#pragma once
#include <string>

#define GT_API __attribute__((visibility("default")))

namespace gt {

// A class template no source of the library instantiates.
template <class T>
class Box {
public:
    explicit Box(T v) : value_(v), sets_(0) {}
    T get() const { return value_; }
    void set(T v) { value_ = v; ++sets_; }
    int sets() const { return sets_; }
private:
    T value_;
    int sets_;
};

// Function templates: no code until something names an instance.
template <class T>
T twice(T v) { return v + v; }

template <class T>
std::string label(const std::string &name, T v) { return name + "=" + std::to_string(v); }

// Inline functions nothing in the library calls.
inline int answer() { return 42; }
inline int spare(int k) { return k + 1000; }

// A class no source mentions.
class Marker {
public:
    explicit Marker(int at) : at_(at) {}
    int at() const { return at_; }
    int moved(int by, int scale = 10) const { return at_ + by * scale; }
private:
    int at_;
};

GT_API int box_version();

}  // namespace gt
