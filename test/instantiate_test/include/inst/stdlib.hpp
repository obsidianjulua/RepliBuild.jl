// Fixture for test_instantiate_live.jl: functions a recipe names that are in
// namespace std (2026-12-12, from spdlog and Boost.Multiprecision). From C++ a
// caller writes `std::make_shared<Widget>(7)`, and the library takes the
// owner it returns by value, as spdlog's logger takes a `sink_ptr`; and a
// library type has its own `std::numeric_limits` specialization, whose
// members are the library's API. The build compiled both and the
// standard-library screen dropped them, without a word. The library's own
// source does not include this header.
#pragma once
#include <limits>
#include <memory>

namespace inst {

class Widget {
public:
    explicit Widget(int v) : v_(v) {}
    int value() const { return v_; }
private:
    int v_;
};

// What the library does with the owner.
inline int widget_value(std::shared_ptr<Widget> w) { return w ? w->value() : -1; }

struct Q { int v; };

}  // namespace inst

namespace std {
template <> struct numeric_limits<inst::Q> {
    static constexpr bool is_specialized = true;
    static inst::Q max() noexcept { return inst::Q{42}; }
    static inst::Q lowest() noexcept { return inst::Q{-42}; }
};
}  // namespace std
