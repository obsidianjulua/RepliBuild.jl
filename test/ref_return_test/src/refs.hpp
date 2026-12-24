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
#include <initializer_list>
#include <list>
#include <map>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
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

// ── The same with every other container, and with views over the argument ────
using Counts = std::map<Text, int, std::less<Text>, Poison<std::pair<const Text, int>>>;
using Ids = std::set<int, std::less<int>, Poison<int>>;
using Names = std::list<Text, Poison<Text>>;
using Entries = std::vector<std::tuple<int, Text>>;

const Counts& same_counts(const Counts& m);
const std::map<std::string, int>& same_std_counts(const std::map<std::string, int>& m);
const Ids& same_ids(const Ids& s);
const Names& same_names(const Names& l);
const std::optional<Text>& same_maybe(const std::optional<Text>& o);
const Entries& same_entries(const Entries& e);
const Text& name_at(const Names& l, int i);                            // an element of the argument
std::string_view view_of(const Text& s);
std::span<const int> head(const Ints& v, std::size_t n);
std::span<const int> tail(std::span<const int> v);                     // over the caller's own memory
std::span<const int> listed(std::initializer_list<int> l);
std::span<const Text> texts(const std::vector<Text>& v);
// Read from the bytes the call returns.
std::optional<int> find(const Ints& v, int x);
std::pair<const Text&, int> longer(const Text& a, const Text& b);
// Built in the caller's buffer, and holding a reference to the argument.
std::pair<const Text&, Text> with_upper(const Text& s);
// Adds to the caller's map, and returns that map, or a view of the key given.
const Counts& put(Counts& m, const Text& key, int n);
std::string_view put_view(Counts& m, const Text& key, int n);
std::span<const int> grow_view(Ints& v, int x);
// Each calls `f` and cannot be thrown through: where a Julia error made `f` give
// 0, what is returned is not readable.
const Counts& quiet_counts(const Counts& m, const std::function<int(int)>& f) noexcept;
std::span<const int> quiet_head(const Ints& v, const std::function<int(int)>& f) noexcept;
std::string_view quiet_view(const Text& s, const std::function<int(int)>& f) noexcept;

// ── An address, never read by the wrapper ───────────────────────────────────
const int& first_of(const Ints& v);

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
const Counts& table();
std::span<const int> digits();
std::string_view slogan();
std::optional<int> lucky(int i);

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
