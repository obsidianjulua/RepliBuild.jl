// A library whose functions take and return arrays: `std::vector` of plain
// data, of vectors, of strings, and the types that only look like one.
#pragma once

#include <cstddef>
#include <deque>
#include <string>
#include <vector>

namespace vec {

// Plain data the wrapper has a struct for.
struct Pt {
    long x;
    long y;
};

enum Color : int { Red, Green = 5, Blue = -2 };

// Not plain data: it has a copy constructor and a destructor of its own, so
// C++ will not copy one by its bytes, and a Julia vector's memory is no array
// of them.
struct Token {
    Token();
    Token(const Token& o);
    ~Token();
    int id;
};
// How many `Token`s are alive.
long live_tokens() noexcept;

// Named like the standard one, and no array: its elements are kept in
// blocks, and `data()` hands out the first block as raw storage, not as
// elements. The compiler says so; the name cannot.
template <class T> class vector {
public:
    vector() noexcept : first_(nullptr), size_(0) {}
    vector(const vector& o) noexcept : first_(o.first_), size_(o.size_) {}
    ~vector() noexcept { first_ = nullptr; }
    const void* data() const noexcept { return first_; }
    std::size_t size() const noexcept { return size_; }
    void grow(std::size_t n) noexcept { size_ += n; }
private:
    void* first_;
    std::size_t size_;
};

// ── Parameters ──────────────────────────────────────────────────────────────
long sum(const std::vector<int>& v);
long sum_value(std::vector<int> v);
long sum_moved(std::vector<int>&& v);
double mean(const std::vector<double>& v) noexcept;
long twice_area(const std::vector<Pt>& path);
std::size_t count_points(const std::vector<std::vector<Pt> >& paths);
long sum_deep(const std::vector<std::vector<std::vector<int> > >& cube);
std::size_t total_chars(const std::vector<std::string>& words);
int count_color(const std::vector<Color>& cs, Color c);
long sum_bytes(const std::vector<unsigned char>& v);
long both(const std::vector<int>& a, int k, const std::vector<int>& b);
std::size_t count_null(const std::vector<const Pt*>& ps);
// Throws std::out_of_range when `i` is past the end.
int at(const std::vector<int>& v, std::size_t i);
// An out-parameter: the library writes the caller's vector.
void append(std::vector<int>& v, int x);
// The address of the elements the function was given: never the caller's.
const void* where(const std::vector<int>& v);

// ── Returns ─────────────────────────────────────────────────────────────────
std::vector<int> iota(int n);
std::vector<Pt> square(long side);
std::vector<std::vector<Pt> > grid(int rows, int cols);
std::vector<std::string> words(int n);
std::vector<double> halves(int n) noexcept;
std::vector<Color> colors();
std::vector<unsigned char> bytes(int n);

class Poly {
public:
    Poly();
    void set(const std::vector<Pt>& p);
    const std::vector<Pt>& points() const;
    const std::vector<Pt>& points_quiet() const noexcept;
    std::vector<Pt>& points_writable();
    const std::vector<Pt>* points_address() const;
    std::size_t size() const;
private:
    std::vector<Pt> pts_;
};
Poly& shared_poly();
const std::vector<std::string>& names();

// ── Overloads ───────────────────────────────────────────────────────────────
// Told apart by what the vector holds.
int kind_of(const std::vector<int>& v);
int kind_of(const std::vector<double>& v);
int scale(std::vector<int> v);
int scale(std::vector<long> v);
// A pointer beside an array of the same elements, under one name: a Julia
// vector goes to the pointer, as it did, and never to both.
int pick(const int* p);
int pick(const std::vector<int>& v);

// ── What only looks like an array a Julia vector is copied into ─────────────
std::size_t count_true(const std::vector<bool>& v);
std::vector<bool> bits(int n);
std::size_t count_tokens(const std::vector<Token>& v);
std::vector<Token> tokens(int n);
double sum_long(const std::vector<long double>& v);
std::size_t block_size(const vector<int>& v);
std::size_t deque_size(const std::deque<int>& d);

}  // namespace vec
