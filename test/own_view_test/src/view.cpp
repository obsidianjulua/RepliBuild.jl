#include "view.hpp"

namespace ov {

static const char text[] = "alpha beta gamma";
static const char nul[] = "a\0b\0c and more";

Slice word(int i) {
    switch (i) {
        case 0: return Slice(text, 5);
        case 1: return Slice(text + 6, 4);
        case 2: return Slice(text + 11, 5);
        case 3: return Slice(nul, 5);
        default: return Slice(text + 6, 0);
    }
}
std::size_t length(const Slice& s) { return s.size(); }
int count(Slice s, char c) {
    int n = 0;
    for (std::size_t i = 0; i < s.size(); ++i) n += s[i] == c;
    return n;
}
std::size_t look_length(const Look& s) { return s.size(); }
std::size_t str_length(const Str& s) { return s.size(); }
Str copy_of(const Slice& s) { return Str(s.data(), s.size()); }
Iterator first() { return Iterator(); }

static char* copy(const char* p, std::size_t n) {
    char* d = new char[n + 1];
    std::memcpy(d, p, n);
    d[n] = 0;
    return d;
}
Text::Text(const std::string& s) : p_(copy(s.data(), s.size())), n_(s.size()) {}
Text::Text(const Text& o) : p_(copy(o.p_, o.n_)), n_(o.n_) {}
Text::~Text() { delete[] p_; }
void Text::assign(const std::string& s) { char* d = copy(s.data(), s.size()); delete[] p_; p_ = d; n_ = s.size(); }

}  // namespace ov
