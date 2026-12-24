// Class templates with a member that is an error for some arguments. C++
// compiles a member where it is used, so each class is fine; `template class
// pt::Vec<double, 2>;` compiles every member and is not.
#pragma once
#include <type_traits>
#include <utility>

namespace pt {

// Eigen's fixed-size matrices: a constructor for one dimension only.
template <class T, int N>
struct Vec {
    T v[N];
    Vec() : v{} {}
    explicit Vec(const T& all) { for (int i = 0; i < N; ++i) v[i] = all; }
    Vec(T x, T y, T z) { static_assert(N == 3, "only for 3-vectors"); v[0] = x; v[1] = y; v[2] = z; }
    const T& get(int i) const { return v[i]; }
    void set(int i, const T& x) { v[i] = x; }
    int size() const { return N; }
};

// Boost.Multiprecision's number<>: an operation for integers only.
template <class T>
struct Num {
    T v{};
    T get() const { return v; }
    Num& add(const Num& o) { v += o.v; return *this; }
    Num& mod(const Num& o) {
        static_assert(std::is_integral<T>::value, "mod is only valid for integer types");
        v %= o.v;
        return *this;
    }
};

// simdjson_result: a conversion nothing converts by, on a temporary.
struct no_conversion {};
template <class T>
struct Result {
    T value;
    long err;                                  // no padding, so Julia builds one from its fields
    int error() const noexcept { return int(err); }
    T get_or(T fallback) const noexcept { return err ? fallback : value; }
    operator no_conversion() && { return std::move(value); }
};

// Every member is fine: instantiated whole, as before.
template <class T>
class Whole {
public:
    Whole() : n_(0) {}
    T bump(T by) { n_ += by; return n_; }
private:
    T n_;
};

}  // namespace pt
