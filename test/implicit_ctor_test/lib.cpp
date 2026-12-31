#include "ic.h"
#include <atomic>

typedef int Count;
#include "loose.h"

namespace ic {

static std::atomic<int> g_live{0};
Tally::Tally() { ++g_live; }
Tally::~Tally() { --g_live; }
int live() { return g_live; }

bool Lock::try_lock() {
    if (held_) { --tries_; return false; }
    held_ = m_.try_lock();
    return held_;
}
void Lock::unlock() { held_ = false; m_.unlock(); }

Named::~Named() {}
int Named::size() const { return static_cast<int>(name_.size()); }

void Clip::add(int x) { v_.push_back(x); }
int Clip::execute() const { int s = 0; for (int x : v_) s += x; return s * scale_; }
std::string Clip::text(std::string head) const { return head + std::to_string(execute()); }
int Clip::run() const { return execute() + 1; }

int Knob::turn() { return static_cast<int>(s_.size()); }
int turned(Knob& k) { return k.turn(); }

int weigh(const Options& o) { return static_cast<int>(o.name.size()) * 10 + o.level; }
int box_size(const Box<int>& b) { return b.size + static_cast<int>(b.items.size()); }
int plain_sum(const Plain& p) { return p.a + p.b; }

int Bound::get() const { return r + static_cast<int>(s.size()); }
Shape::~Shape() {}
int Shape::twice() const { return 2 * sides(); }
Fixed::Fixed(int n) : s(static_cast<size_t>(n), 'x') {}
int Fixed::get() const { return static_cast<int>(s.size()); }
int Loose::get() const { return n_ + static_cast<int>(s_.size()); }

}  // namespace ic
