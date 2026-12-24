// Functions that return a reference or a pointer into an argument. Called from
// Julia with a Julia string or vector, that argument is a temporary the
// wrapper builds and ends, so the result has to be read before it is ended.
// `Poison` writes '#' over every block it takes back: a read that comes too
// late sees '#', always, never what happens to be left there.
// Read by test_ref_returns_live.jl.
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace rr {

// Blocks `Poison` has given out and not taken back.
long live_blocks() noexcept;
void* poison_take(std::size_t bytes);
void poison_give_back(void* p, std::size_t bytes) noexcept;

template <class T> struct Poison {
    using value_type = T;
    Poison() noexcept {}
    template <class U> Poison(const Poison<U>&) noexcept {}
    T* allocate(std::size_t n) { return static_cast<T*>(poison_take(n * sizeof(T))); }
    void deallocate(T* p, std::size_t n) noexcept { poison_give_back(p, n * sizeof(T)); }
    template <class U> bool operator==(const Poison<U>&) const noexcept { return true; }
    template <class U> bool operator!=(const Poison<U>&) const noexcept { return false; }
};

using Text = std::basic_string<char, std::char_traits<char>, Poison<char>>;
using Ints = std::vector<int, Poison<int>>;
using Pairs = std::vector<std::array<double, 2>, Poison<std::array<double, 2>>>;

// ── A reference to an argument, read into a Julia value ─────────────────────
const std::string& pick(const std::string& a, const std::string& b);   // the longer one
const Text& pick_text(const Text& a, const Text& b);                   // the longer one
const std::vector<int>& same(const std::vector<int>& v);
const Ints& same_ints(const Ints& v);
const std::array<double, 2>& front(const Pairs& v);
const std::array<int, 3>& same_array(const std::array<int, 3>& a);
// The characters of the argument; null for an empty one.
const char* chars_of(const Text& s);
// A copy the caller gives back through rr_give_back (`[wrap.cstring_owned]`).
char* copy_of(const Text& s);
// What follows the first space of the caller's own characters.
const char* after_space(std::string_view s);

// ── An address, never read by the wrapper ───────────────────────────────────
const int& first_of(const Ints& v);
std::string_view view_of(const Text& s);

// ── Beside the rest of what a call can carry ────────────────────────────────
// Throws std::invalid_argument when `fail`.
const Text& checked(const Text& s, bool fail);
// Appends to the caller's vector, and returns that vector.
const Ints& grow(Ints& v, int x);
// Calls `f` with each element, and returns the vector.
const Ints& visit(const Ints& v, std::function<int(int)> f);
// A new object, built in the caller's buffer beside two temporaries.
Text joined(const Text& a, const Text& b);

// ── Nothing temporary ───────────────────────────────────────────────────────
const std::string& greeting();
const char* motto(int i);
const std::vector<int>& primes();

// ── An object that ends when Julia collects it ──────────────────────────────
class Named {
public:
    explicit Named(const Text& name);
    Named(const Named& o);
    ~Named();
    const Text& name() const;
    const char* c_name() const;
private:
    Text name_;
};
Named make_named(const Text& name);

}  // namespace rr

extern "C" void rr_give_back(char* p);
