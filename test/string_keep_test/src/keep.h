#pragma once
// A class that keeps a view of the std::string it is given, and the same class
// without the sign C++ libraries give for it: a deleted rvalue overload, which
// makes a temporary a compile error (simdjson's dom::parser::parse_many).
// Read by test_string_keep_live.jl.
#include <cstddef>
#include <string>

namespace sk {

// Keeps a view of the string, and says so: C++ refuses a temporary here.
class Keep {
public:
    Keep() : p_(nullptr), n_(0) {}
    explicit Keep(const std::string& s) noexcept : p_(s.data()), n_(s.size()) {}
    Keep(const std::string&& s) = delete;
    void hold(const std::string& s) noexcept { p_ = s.data(); n_ = s.size(); }
    void hold(const std::string&& s) = delete;
    // The string is the second parameter, and the twin deletes `std::string&&`.
    void hold_from(int k, const std::string& s) noexcept { p_ = s.data() + k; n_ = s.size() - k; }
    void hold_from(int k, std::string&& s) = delete;
    // Reads the string during the call only: no twin, a Julia string is fine.
    size_t measure(const std::string& s) const noexcept { return s.size() + n_; }
    const char* data() const noexcept { return p_; }
    size_t length() const noexcept { return n_; }
    int tag() const;
private:
    const char* p_;
    size_t n_;
};

// The same thing, with nothing that says it keeps the string.
class Peek {
public:
    Peek() : p_(nullptr), n_(0) {}
    void hold(const std::string& s) noexcept { p_ = s.data(); n_ = s.size(); }
    const char* data() const noexcept { return p_; }
    size_t length() const noexcept { return n_; }
    int tag() const;
private:
    const char* p_;
    size_t n_;
};

// A free function that keeps a view, with its deleted twin.
void remember(const std::string& s) noexcept;
void remember(const std::string&& s) = delete;
const char* remembered() noexcept;
size_t remembered_length() noexcept;

// Writes the string it is given: may throw (a thunk), and noexcept (a plain call).
void append_to(std::string& s, const char* t);
void append_nx(std::string& s, const char* t) noexcept;
// Takes one by value, and by `const&` (reads only).
size_t count_a(std::string s);
size_t length_of(const std::string& s);
// Moves out of its by-value parameter.
size_t consume(std::string s);

}  // namespace sk
