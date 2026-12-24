// Member functions with a ref-qualifier, all inline and called by nothing.
// `fill` is simdjson's `dom::parser::parse`: `&`, with the `&&` twin deleted so
// a temporary cannot hand out a view into itself. `for_each` is toml++'s
// `table::for_each`: one template, one overload per kind of object.
#pragma once
#include <functional>

namespace mg {

class Parser {
public:
    Parser() : n_(0) {}
    int fill(int v) & { n_ = v; return n_ * 2; }
    int fill(int v) && = delete;
    int peek() const& { return n_; }
    // Both kinds: C++ gives an object that is no temporary to the first.
    int take() & { return n_; }
    int take() && { int v = n_; n_ = -1; return v; }
    int value() const& { return n_; }
    int value() && { int v = n_; n_ = -1; return v; }
    // Only for a temporary.
    int drain() && { int v = n_; n_ = 0; return v; }
    int scaled(int by, int plus = 1) & { return n_ * by + plus; }
    // A plain member beside a template of its name: named through a call.
    template <class T> int mix(T v) & { return 100 + int(v); }
    int mix(int v) & { return 200 + v; }
    int plain(int v) const { return n_ + v; }
    template <class F> Parser& for_each(F&& f) & { f(n_); return *this; }
    template <class F> Parser&& for_each(F&& f) && { f(n_); return static_cast<Parser&&>(*this); }
    template <class F> const Parser& for_each(F&& f) const& { f(n_ + 1000); return *this; }
private:
    int n_;
};

}  // namespace mg
