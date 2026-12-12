#include "box.hpp"

namespace tb {

template struct Box<int>;   // every member of Box<int> is in the library

Box<int> make_box(int v) { return Box<int>(v); }

int sum(const std::vector<int>& xs) {
    int s = 0;
    for (int x : xs) s += x;
    return s;
}

}  // namespace tb
