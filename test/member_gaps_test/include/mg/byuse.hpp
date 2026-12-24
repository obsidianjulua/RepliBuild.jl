// Functions that have no address to take: constructor templates' instances,
// and friends defined inside their class, which no qualified name finds.
#pragma once

namespace mg {

// Plain data, whose only way in from a value is a constructor template: the
// shape of Eigen's `Ref(const DenseBase<Derived>&)`.
struct Box {
    double v;
    template <class T> explicit Box(const T& x) : v(double(x) * 2) {}
    template <class T> Box(T a, T b, int scale = 10) : v(double(a + b) * scale) {}
    // Inlined into every caller whatever the flags: Eigen marks its own so.
    template <class T> __attribute__((always_inline)) explicit Box(T* p) : v(double(*p) + 0.5) {}
    explicit Box(char) : v(-1) {}
    double get() const { return v; }
};

// Not plain data: toml++'s `value(Args&&...)`, made with `new`.
extern int live_vals;
template <class T>
class Val {
public:
    template <class... A> explicit Val(A&&... a) : v_(static_cast<A&&>(a)...) { ++live_vals; }
    ~Val() { --live_vals; }
    T get() const { return v_; }
private:
    T v_;
};
typedef Val<long> LongVal;

struct Day {
    int d;
    friend constexpr bool operator==(Day a, Day b) noexcept { return a.d == b.d; }
    friend bool operator<(const Day& a, const Day& b) { return a.d < b.d; }
    friend int join(const Day& a, int n) { return a.d * 100 + n; }
    friend __attribute__((always_inline)) int gone(const Day& a) { return a.d; }
};
// A visible overload of a friend's name.
inline int join(double a, int n) { return int(a) + n; }

namespace same {
inline int same(int x) { return x + 1; }
}

inline namespace v1 {
template <class T>
class Pair {
public:
    Pair() : a_(), b_() {}
    Pair(T a, T b) : a_(a), b_(b) {}
    T first() const { return a_; }
    friend bool operator==(const Pair& x, const Pair& y) { return x.a_ == y.a_ && x.b_ == y.b_; }
    friend void swap(Pair& x, Pair& y) noexcept { T a = x.a_, b = x.b_; x.a_ = y.a_; x.b_ = y.b_; y.a_ = a; y.b_ = b; }
private:
    T a_, b_;
};
}  // namespace v1

}  // namespace mg
