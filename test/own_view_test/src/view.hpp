// A library's own view of characters, with the members such a class has (leveldb's Slice,
// re2's StringPiece): what its own functions return and keep.
#pragma once

#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>

namespace ov {

class Slice {
public:
    Slice() : p_(""), n_(0) {}
    Slice(const char* p, std::size_t n) noexcept : p_(p), n_(n) {}
    Slice(const std::string& s) : p_(s.data()), n_(s.size()) {}      // keeps s's characters
    void assign(const std::string& s) { p_ = s.data(); n_ = s.size(); }
    Slice& operator=(const std::string& s) { p_ = s.data(); n_ = s.size(); return *this; }

    const char* data() const { return p_; }                          // no terminator
    std::size_t size() const { return n_; }
    const char* begin() const noexcept { return p_; }
    const char* end() const noexcept { return p_ + n_; }
    const char* c_str() const { return p_; }
    char operator[](std::size_t i) const { return p_[i]; }
    const char* kind() const { return "a slice"; }                   // a C string of its own
    void remove_prefix(std::size_t n) { p_ += n; n_ -= n; }

    // These read the string they are given, and keep nothing.
    bool starts_with(const std::string& s) const { return n_ >= s.size() && std::memcmp(p_, s.data(), s.size()) == 0; }
    bool consume(const std::string& s) { if (!starts_with(s)) return false; remove_prefix(s.size()); return true; }
    std::string str() const { return std::string(p_, n_); }
private:
    const char* p_;
    std::size_t n_;
};

// A string class of the library's, which owns its characters, and a view made over one.
class Str {
public:
    Str(const char* p, std::size_t n) : s_(p, n) {}
    const char* data() const { return s_.data(); }
    std::size_t size() const { return s_.size(); }
private:
    std::string s_;
};
class Look {
public:
    Look() noexcept : p_(nullptr), n_(0) {}
    Look(const char* p, std::size_t n) noexcept : p_(p), n_(n) {}
    Look(const Str& s) : p_(s.data()), n_(s.size()) {}
    Look(std::string_view s, int skip, int drop) : p_(s.data() + skip), n_(s.size() - skip - drop) {}
    const char* data() const noexcept { return p_; }
    std::size_t size() const noexcept { return n_; }
private:
    const char* p_;
    std::size_t n_;
};

// Has data() and size(), and is no view: it owns its characters, with a terminator.
class Text {
public:
    Text(const std::string& s);
    Text(const Text& o);
    ~Text();
    void assign(const std::string& s);
    const char* data() const { return p_; }
    std::size_t size() const { return n_; }
private:
    char* p_;
    std::size_t n_;
};

Slice word(int i);                      // words of "alpha beta gamma"; 3 has a NUL inside, 4 is empty
std::size_t length(const Slice& s);
int count(Slice s, char c);
std::size_t look_length(const Look& s);
std::size_t str_length(const Str& s);
Str copy_of(const Slice& s);

class Iterator {
public:
    Iterator() : at_(0) {}
    Slice key() const { return word(at_); }
    void next() { ++at_; }
private:
    int at_;
};
Iterator first();

}  // namespace ov
