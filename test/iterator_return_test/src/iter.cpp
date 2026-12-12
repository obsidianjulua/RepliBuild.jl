#include "iter.hpp"

namespace vit {

Bag::Bag() : items_{{1, 2.0}, {3, 4.0}, {5, 6.0}} {}

Bag::iterator Bag::last() { return items_.end() - 1; }

int Bag::count() const { return static_cast<int>(items_.size()); }

int Bag::read_a(iterator it) const noexcept { return it->a; }

int Bag::read_a_checked(iterator it) const { return it->a; }

double Bag::read_b(const_iterator it) const noexcept { return it->b; }

long Bag::distance(iterator from, iterator to) const noexcept { return static_cast<long>(to - from); }

Cursor<Item *> Bag::cursor() noexcept { return Cursor<Item *>(items_.data() + 1); }

int Bag::read_cursor(Cursor<Item *> c) const noexcept { return c.p->a; }

Bag::iterator next_item(Bag::iterator it) noexcept { return it + 1; }

}
