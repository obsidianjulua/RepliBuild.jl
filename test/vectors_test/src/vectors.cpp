#include "vectors.hpp"

#include <stdexcept>

namespace vec {

static long g_tokens = 0;
Token::Token() : id(0) { ++g_tokens; }
Token::Token(const Token& o) : id(o.id) { ++g_tokens; }
Token::~Token() { --g_tokens; }
long live_tokens() noexcept { return g_tokens; }

// ── Parameters ──────────────────────────────────────────────────────────────
long sum(const std::vector<int>& v) {
    long s = 0;
    for (int x : v) s += x;
    return s;
}
long sum_value(std::vector<int> v) {
    long s = 0;
    for (int x : v) s += x;
    v.clear();                       // its own copy: the caller's is untouched
    return s;
}
long sum_moved(std::vector<int>&& v) {
    std::vector<int> mine(static_cast<std::vector<int>&&>(v));
    long s = 0;
    for (int x : mine) s += x;
    return s;
}
double mean(const std::vector<double>& v) noexcept {
    if (v.empty()) return 0.0;
    double s = 0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}
long twice_area(const std::vector<Pt>& p) {
    long a = 0;
    for (std::size_t i = 0, n = p.size(); i < n; ++i) {
        const Pt& u = p[i];
        const Pt& w = p[(i + 1) % n];
        a += u.x * w.y - w.x * u.y;
    }
    return a;
}
std::size_t count_points(const std::vector<std::vector<Pt> >& paths) {
    std::size_t n = 0;
    for (const auto& p : paths) n += p.size();
    return n;
}
long sum_deep(const std::vector<std::vector<std::vector<int> > >& cube) {
    long s = 0;
    for (const auto& plane : cube)
        for (const auto& row : plane)
            for (int x : row) s += x;
    return s;
}
std::size_t total_chars(const std::vector<std::string>& words) {
    std::size_t n = 0;
    for (const auto& w : words) n += w.size();
    return n;
}
int count_color(const std::vector<Color>& cs, Color c) {
    int n = 0;
    for (Color x : cs) n += (x == c);
    return n;
}
long sum_bytes(const std::vector<unsigned char>& v) {
    long s = 0;
    for (unsigned char x : v) s += x;
    return s;
}
long both(const std::vector<int>& a, int k, const std::vector<int>& b) {
    return sum(a) * k + sum(b);
}
std::size_t count_null(const std::vector<const Pt*>& ps) {
    std::size_t n = 0;
    for (const Pt* p : ps) n += (p == nullptr);
    return n;
}
int at(const std::vector<int>& v, std::size_t i) { return v.at(i); }
void append(std::vector<int>& v, int x) { v.push_back(x); }
const void* where(const std::vector<int>& v) { return v.data(); }

// ── Returns ─────────────────────────────────────────────────────────────────
std::vector<int> iota(int n) {
    std::vector<int> v;
    for (int i = 1; i <= n; ++i) v.push_back(i);
    return v;
}
std::vector<Pt> square(long side) { return {{0, 0}, {side, 0}, {side, side}, {0, side}}; }
std::vector<std::vector<Pt> > grid(int rows, int cols) {
    std::vector<std::vector<Pt> > g;
    for (int r = 0; r < rows; ++r) {
        std::vector<Pt> row;
        for (int c = 0; c < cols + r; ++c) row.push_back(Pt{r, c});
        g.push_back(row);
    }
    return g;
}
std::vector<std::string> words(int n) {
    std::vector<std::string> w;
    for (int i = 0; i < n; ++i) w.push_back(std::string(static_cast<std::size_t>(i) * 9, static_cast<char>('a' + i % 26)));
    return w;
}
std::vector<double> halves(int n) noexcept {
    std::vector<double> v;
    for (int i = 0; i < n; ++i) v.push_back(i * 0.5);
    return v;
}
std::vector<Color> colors() { return {Red, Green, Blue, Green}; }
std::vector<unsigned char> bytes(int n) {
    std::vector<unsigned char> v;
    for (int i = 0; i < n; ++i) v.push_back(static_cast<unsigned char>(250 + i));
    return v;
}

Poly::Poly() {}
void Poly::set(const std::vector<Pt>& p) { pts_ = p; }
const std::vector<Pt>& Poly::points() const { return pts_; }
const std::vector<Pt>& Poly::points_quiet() const noexcept { return pts_; }
std::vector<Pt>& Poly::points_writable() { return pts_; }
const std::vector<Pt>* Poly::points_address() const { return &pts_; }
std::size_t Poly::size() const { return pts_.size(); }
Poly& shared_poly() {
    static Poly p;
    return p;
}
const std::vector<std::string>& names() {
    static const std::vector<std::string> n = {"alpha", "", "a name that is longer than a short string's own buffer"};
    return n;
}

// ── Overloads ───────────────────────────────────────────────────────────────
int kind_of(const std::vector<int>& v) { return 100 + static_cast<int>(v.size()); }
int kind_of(const std::vector<double>& v) { return 200 + static_cast<int>(v.size()); }
int scale(std::vector<int> v) { return 4 * static_cast<int>(v.size()); }
int scale(std::vector<long> v) { return 8 * static_cast<int>(v.size()); }
int pick(const int* p) { return p ? 10 + *p : 0; }
int pick(const std::vector<int>& v) { return 20 + static_cast<int>(v.size()); }

// ── What only looks like an array ───────────────────────────────────────────
std::size_t count_true(const std::vector<bool>& v) {
    std::size_t n = 0;
    for (bool b : v) n += b;
    return n;
}
std::vector<bool> bits(int n) { return std::vector<bool>(static_cast<std::size_t>(n), true); }
std::size_t count_tokens(const std::vector<Token>& v) { return v.size(); }
std::vector<Token> tokens(int n) { return std::vector<Token>(static_cast<std::size_t>(n)); }
double sum_long(const std::vector<long double>& v) {
    long double s = 0;
    for (long double x : v) s += x;
    return static_cast<double>(s);
}
std::size_t block_size(const vector<int>& v) { return v.size(); }
std::size_t deque_size(const std::deque<int>& d) { return d.size(); }

}  // namespace vec
