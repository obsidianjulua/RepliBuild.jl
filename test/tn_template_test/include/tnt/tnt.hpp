// Fixture for test_tn_names_live.jl: templates constrained the enable_if way,
// a defaulted non-type template parameter whose type depends on another
// template parameter. clang 17 and later mangle that parameter's declaration
// with the Itanium `Tn` prefix, which the libstdc++ Julia loads cannot
// demangle. Nothing in the library's own source uses them: the recipe's
// [types] instantiate names each instance.
#pragma once
#include <type_traits>

namespace tnt {

template <class T> struct Box {
    T v;
    // A member function template of a class template, C++11 spelling.
    template <class S = T, typename std::enable_if<std::is_floating_point<S>::value, int>::type = 0>
    T twice() const { return v + v; }
    // One that takes a parameter of the constrained type.
    template <class S = T, typename std::enable_if<std::is_floating_point<S>::value, int>::type = 0>
    T scaled(S k) const { return v * k; }
};

// A free function template, C++11 spelling.
template <class T, typename std::enable_if<std::is_floating_point<T>::value, int>::type = 0>
T half_of(T x) { return x / 2; }

// C++17 spelling (`enable_if_t`, `is_integral_v`), noexcept: a plain call.
template <class T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
int doubled(T x) noexcept { return static_cast<int>(x) * 2; }

int version();
double box_read(const Box<double>* b);

}  // namespace tnt
