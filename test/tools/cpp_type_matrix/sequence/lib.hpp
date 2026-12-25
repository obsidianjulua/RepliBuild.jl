#pragma once
#include <cstddef>
#include <vector>
// A sequence of the library's own: what it has is what makes it one.
class Ring {
public:
    typedef int value_type;
    typedef std::vector<int>::const_iterator const_iterator;
    Ring() {}
    template <class It> Ring(It b, It e) : v_(b, e) {}
    void push_back(int x) { v_.push_back(x); }
    const_iterator begin() const { return v_.begin(); }
    const_iterator end() const { return v_.end(); }
    std::size_t size() const { return v_.size(); }
private:
    std::vector<int> v_;
};
