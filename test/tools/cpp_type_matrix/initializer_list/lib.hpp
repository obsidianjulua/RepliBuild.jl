#pragma once
#include <initializer_list>
#include <memory>
#include <vector>
struct IBox { int v; };
// A class written to be made from a list: Bag{10, 20}.
class Bag {
public:
    Bag(std::initializer_list<int> l);
    int total() const;
private:
    std::vector<int> v_;
};
