// A class whose members return std::vector<T>::iterator by value (toml++'s
// toml::path, 2026-12-11). libstdc++ spells the iterator
// __gnu_cxx::__normal_iterator<T *, std::vector<T>>: one pointer, trivially
// copyable, eight bytes. The `*` in its template arguments was read as the
// return's own declarator, so the plain call declared `Any` as its return and
// the whole wrap was refused.
#pragma once
#include <vector>

namespace vit {

struct Item { int a; double b; };

// The same shape (one pointer, a `*` in the template arguments) with a copy
// constructor and destructor of its own: C++ returns and passes it through a
// hidden pointer, so even a noexcept function crossing it takes its thunk.
template <class P> struct Cursor {
    P p;
    Cursor(P q) : p(q) {}
    Cursor(const Cursor& o) : p(o.p) {}
    ~Cursor() {}
};

class Bag {
public:
    Bag();
    using iterator = std::vector<Item>::iterator;
    using const_iterator = std::vector<Item>::const_iterator;

    // Inline and noexcept: a plain call, defined by the build's forced unit.
    iterator begin() noexcept { return items_.begin(); }
    iterator end() noexcept { return items_.end(); }
    const_iterator cbegin() const noexcept { return items_.cbegin(); }
    // The same return, not noexcept: through a thunk.
    iterator first() { return items_.begin(); }
    // Out of line, not noexcept.
    iterator last();

    int count() const;
    // An iterator passed back by value and dereferenced by the library.
    int read_a(iterator it) const noexcept;
    int read_a_checked(iterator it) const;
    double read_b(const_iterator it) const noexcept;
    long distance(iterator from, iterator to) const noexcept;

    Cursor<Item *> cursor() noexcept;
    int read_cursor(Cursor<Item *> c) const noexcept;

private:
    std::vector<Item> items_;
};

// A free function taking and returning the iterator by value.
Bag::iterator next_item(Bag::iterator it) noexcept;

}
