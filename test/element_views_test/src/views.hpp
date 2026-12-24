// Fixture for test_element_views_live.jl: views of elements a Julia vector's own
// memory goes behind, and types that only look like one. Every function lets C++ say
// what it received.
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ev {

struct Pt { double x; double y; };
enum class Color : unsigned char { Red = 1, Green = 2, Blue = 3 };

// std::span, read and written, by value, by const& and by &&.
long sum(std::span<const int> v) noexcept;
long sum_ref(const std::span<const int>& v);
long sum_moved(std::span<const int>&& v);
double mean(std::span<const double> v);
void scale(std::span<double> v, double by);
double area(std::span<const Pt> v);
int reds(std::span<const Color> v);
long dot4(const std::span<const int, 4>& v);
std::uintptr_t where(std::span<const int> v);
int bytes_sum(std::span<const std::uint8_t> v);
int letters(std::span<const char> v);                  // bytes: the library asked for a span
void checked(std::span<int> v, int limit);           // throws past the limit

// A library's own view: a pointer and a count, with begin and end.
template <class T> class Slice {
public:
    Slice() : p_(nullptr), n_(0) {}
    Slice(T* p, std::size_t n) : p_(p), n_(n) {}
    T* data() const { return p_; }
    std::size_t size() const { return n_; }
    T* begin() const { return p_; }
    T* end() const { return p_ + n_; }
private:
    T* p_;
    std::size_t n_;
};
long slice_sum(Slice<const long> v);
void slice_fill(const Slice<int>& v, int x);
int upper(Slice<char> text);                          // writes through a view of char

// Owns its elements, and has all a view is known by but what makes it one.
class Owner {
public:
    Owner(const int* p, std::size_t n);
    Owner(const Owner& o);
    ~Owner();
    const int* data() const { return p_; }
    std::size_t size() const { return n_; }
private:
    int* p_;
    std::size_t n_;
};
long owner_sum(const Owner& o);

// Holds its elements inside it: plain data, and no view either.
class Inline4 {
public:
    Inline4(const int* p, std::size_t n) : n_(n < 4 ? n : 4) { for (std::size_t i = 0; i < n_; ++i) e_[i] = p[i]; }
    const int* data() const { return e_; }
    std::size_t size() const { return n_; }
private:
    int e_[4] = {0, 0, 0, 0};
    std::size_t n_;
};
long inline_sum(const Inline4& v);

// A view of characters: a Julia string's, not a vector's.
class TextSlice {
public:
    TextSlice(const char* p, std::size_t n) : p_(p), n_(n) {}
    const char* data() const { return p_; }
    std::size_t size() const { return n_; }
private:
    const char* p_;
    std::size_t n_;
};
std::size_t text_length(TextSlice t);
std::size_t view_length(std::string_view t);

// Returned: over memory the library keeps.
std::span<const int> table();
Slice<const Pt> corners();
Slice<int> nothing();
std::span<const std::string> names();
// ...with a function that has the sibling's name.
std::span<const int> evens();
int evens_struct();

class Store {
public:
    Store() : v_{1, 2, 3} {}
    std::span<int> items() { return v_; }
    std::span<const int> items() const { return v_; }
    long total() const;
private:
    std::vector<int> v_;
};
Store& store();

// Overload sets: where a vector already goes somewhere, it still goes there.
int beside_vector(std::span<const int> v);
int beside_vector(const std::vector<int>& v);
int beside_pointer(std::span<const int> v);
int beside_pointer(const int* v);
int beside_list(std::span<const int> v);
int beside_list(std::initializer_list<int> v);
int by_element(std::span<const int> v);
int by_element(std::span<const double> v);
int beside_scalar(std::span<const int> v);
int beside_scalar(int v);

}  // namespace ev
