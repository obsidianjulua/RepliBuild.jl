#include "co.hpp"
#include <cstring>
namespace co {
static int g_live = 0;
static std::string g_last;
static std::string show(const Cell& v) { return std::to_string(v.which()) + ":" + std::to_string(v.number()); }
static int ran(int base, const Cell::Array& a) {
    g_last.clear();
    for (const Cell& v : a) g_last += show(v) + " ";
    return base + (int)a.size();
}
static int ran(int base, const Cell::Object& o) {
    g_last.clear();
    for (const auto& e : o) g_last += e.first + "=" + show(e.second) + " ";
    return base + (int)o.size();
}
template <class T> static int ran_numbers(int base, const std::vector<T>& v) {
    g_last.clear();
    for (T x : v) g_last += std::to_string((int)x) + " ";
    return base + (int)v.size();
}
static int ran(int base, const std::vector<std::string>& v) {
    g_last.clear();
    for (const std::string& s : v) g_last += s + " ";
    return base + (int)v.size();
}

Cell::Cell() { ++g_live; }
Cell::Cell(int i) : which_(100), number_(i) { ++g_live; }
Cell::Cell(const Array& a) : which_(ran(200, a)) { ++g_live; }
Cell::Cell(const Object& o) : which_(ran(300, o)) { ++g_live; }
Cell::Cell(std::vector<unsigned char>&& b) : which_(ran_numbers(400, b)) { std::vector<unsigned char> mine(std::move(b)); ++g_live; }
Cell::Cell(const std::vector<int>& v) : which_(ran_numbers(500, v)) { ++g_live; }
Cell::Cell(const std::vector<std::string>& v) : which_(ran(600, v)) { ++g_live; }
Cell::Cell(const Cell& o) : which_(o.which_), number_(o.number_), text_(o.text_) { ++g_live; }
Cell& Cell::operator=(const Cell& o) { which_ = o.which_; number_ = o.number_; text_ = o.text_; return *this; }
Cell::~Cell() { --g_live; }
int Cell::which() const { return which_; }
int Cell::number() const { return number_; }
bool Cell::operator<(const Cell& o) const { return number_ < o.number_; }
int live() { return g_live; }
std::string last() { return g_last; }

int two(const Cell::Array& a) { return ran(200, a); }
int two(std::vector<unsigned char>&& b) { int r = ran_numbers(400, b); std::vector<unsigned char> mine(std::move(b)); return r; }

int all(int i) { g_last = std::to_string(i); return 100; }
int all(const Cell::Array& a) { return ran(200, a); }
int all(const Cell::Object& o) { return ran(300, o); }
int all(const std::vector<unsigned char>& b) { return ran_numbers(700, b); }
int all(std::vector<unsigned char>&& b) { return ran_numbers(400, b); }
int all(const std::vector<int>& v) { return ran_numbers(500, v); }
int all(const std::vector<std::string>& v) { return ran(600, v); }

int plain(const std::vector<int>& v) { return ran_numbers(500, v); }
int plain(const std::vector<std::string>& v) { return ran(600, v); }

int text(const char* s) { g_last = s; return 800 + (int)std::strlen(s); }
int text(const Cell::Array& a) { return ran(200, a); }
int text(const Cell::Object& o) { return ran(300, o); }
int text(std::vector<unsigned char>&& b) { return ran_numbers(400, b); }

int mapped(const Cell::Object& o) { return ran(300, o); }
int mapped(const std::vector<int>& v) { return ran_numbers(500, v); }

int taken(Cell::Array a) { return ran(200, a); }
int taken(std::vector<int> v) { return ran_numbers(500, v); }
int grown(Cell::Array& a) { int r = ran(200, a); a.push_back(Cell(99)); return r; }
int grown(std::vector<int>& v) { int r = ran_numbers(500, v); v.push_back(99); return r; }

int one_vector(const Cell::Array& a) { return ran(200, a); }
int one_set(const std::set<Cell>& s) { return ran(900, Cell::Array(s.begin(), s.end())); }
int one_map(const Cell::Object& o) { return ran(300, o); }
int one_optional(const std::optional<Cell>& v) { return v ? ran(1000, Cell::Array{*v}) : 1000; }
int one_variant(const std::variant<int, Cell>& v) {
    if (v.index() == 0) { g_last = std::to_string(std::get<0>(v)); return 1100; }
    return ran(1100, Cell::Array{std::get<1>(v)});
}
Holder::Holder() {}
Holder::~Holder() {}
std::string held_in(const Holder& h) {
    std::string s;
    for (const Cell& v : h.cells) s += show(v) + " ";
    s += "| ";
    for (const auto& e : h.named) s += e.first + "=" + show(e.second) + " ";
    s += "| ";
    for (const Cell& v : h.sorted) s += show(v) + " ";
    s += "| ";
    if (h.maybe) s += show(*h.maybe);
    return s;
}

Cell::Array make_cells(int n) { Cell::Array a; for (int i = 0; i < n; ++i) a.push_back(Cell(i)); return a; }
Cell::Object make_named() { Cell::Object o; o.emplace("a", Cell(1)); o.emplace("b", Cell(2)); return o; }
std::vector<int> make_ints(int n) { std::vector<int> v; for (int i = 0; i < n; ++i) v.push_back(i); return v; }
std::vector<unsigned char> make_bytes(int n) { return std::vector<unsigned char>((size_t)n, 7); }
std::vector<std::string> make_strings(int n) { return std::vector<std::string>((size_t)n, "s"); }
Cell::Array* new_cells(int n) { return new Cell::Array(make_cells(n)); }
void free_cells(Cell::Array* a) { delete a; }
}
