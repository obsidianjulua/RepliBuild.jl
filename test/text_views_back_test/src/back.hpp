// A library that hands views of characters to its caller: returned by value and by
// `const&`, held by its records, given to a callback. The standard view, and one of its own.
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace tvb {

// The library's own view: the count first, and names no standard library uses.
class Slice {
public:
    constexpr Slice() noexcept : count_(0), begin_(nullptr) {}
    constexpr Slice(const char* s, std::size_t n) noexcept : count_(n), begin_(s) {}
    constexpr const char* data() const noexcept { return begin_; }
    constexpr std::size_t size() const noexcept { return count_; }
private:
    std::size_t count_;
    const char* begin_;
};

// What only looks like one: a pointer and a number; characters it owns; bytes that are no `char`.
struct Entry {
    const char* key;
    std::size_t hash;
};
class Owner {
public:
    Owner(const char* s, std::size_t n);
    Owner(const Owner& o);
    ~Owner();
    const char* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
private:
    char* data_;
    std::size_t size_;
};
class Bytes {
public:
    Bytes(const char* s, std::size_t n) noexcept : data_(reinterpret_cast<const unsigned char*>(s)), size_(n) {}
    const unsigned char* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
private:
    const unsigned char* data_;
    std::size_t size_;
};
Entry entry();
Owner owner();
Bytes bytes();
std::wstring_view wide();

// ── Returned ────────────────────────────────────────────────────────────────
std::string_view word(int i);                             // "" for 0, a NUL inside for 1, long for 2
std::string_view nothing();                               // data() is null
std::string_view word_quiet() noexcept;
const std::string_view& kept();
const std::string_view& kept_quiet() noexcept;
Slice slice(int i);
const Slice& kept_slice();
void keep(const char* s);                                 // what kept() and kept_slice() are over from now on

// Over what they are given.
std::string_view trimmed(std::string_view s);
std::string_view after_space(const std::string& s);
Slice own_tail(const std::string& s, std::size_t n);

// One name, three kinds of text.
std::string_view label(int i);
const char* label(double x);
std::string label(const Entry& e);
// The library has a function of the sibling's name.
std::string_view title();
int title_struct();

class Node {
public:
    explicit Node(const char* n) : name_(n) {}
    virtual ~Node();
    virtual std::string_view kind() const;
    std::string_view name() const { return name_; }
    const Slice& tag() const;
private:
    std::string name_;
};
class Leaf : public Node {
public:
    explicit Leaf(const char* n) : Node(n) {}
    std::string_view kind() const override;
};
Node* shared_leaf();

// ── Held ────────────────────────────────────────────────────────────────────
struct Msg {
    int level;
    std::string_view payload;
    Slice tag;
    Bytes raw;
};
struct Envelope {
    std::string owned;                                    // so that a returned one is held
    Msg msg;
    const std::string_view fixed;
    Slice seal;
};
Envelope envelope(const char* owned);
Envelope* shared_envelope();
void set_payload(Msg& m, const char* s);
int each(const std::function<int(const Msg&)>& f, int n);
std::vector<std::string_view> words();

}  // namespace tvb
