#include "refs.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace rr {

static std::atomic<long> g_live{0};

long live_blocks() noexcept { return g_live.load(); }
void* poison_take(std::size_t bytes) {
    void* p = std::malloc(bytes);
    if (!p) throw std::bad_alloc();
    ++g_live;
    return p;
}
// The block is written over and kept: nothing else is ever given its address,
// so what a late read sees is '#' and nothing else.
void poison_give_back(void* p, std::size_t bytes) noexcept {
    std::memset(p, '#', bytes);
    --g_live;
}

const std::string& pick(const std::string& a, const std::string& b) { return a.size() >= b.size() ? a : b; }
const Text& pick_text(const Text& a, const Text& b) { return a.size() >= b.size() ? a : b; }
const std::vector<int>& same(const std::vector<int>& v) { return v; }
const Ints& same_ints(const Ints& v) { return v; }
const std::array<double, 2>& front(const Pairs& v) { return v.at(0); }
const std::array<int, 3>& same_array(const std::array<int, 3>& a) { return a; }
const char* chars_of(const Text& s) { return s.empty() ? nullptr : s.c_str(); }
char* copy_of(const Text& s) {
    if (s.empty()) return nullptr;
    char* p = static_cast<char*>(poison_take(s.size() + 1));
    std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}
const int& first_of(const Ints& v) { return v.at(0); }
std::string_view view_of(const Text& s) { return std::string_view(s.data(), s.size()); }

const Counts& same_counts(const Counts& m) { return m; }
const std::map<std::string, int>& same_std_counts(const std::map<std::string, int>& m) { return m; }
const Ids& same_ids(const Ids& s) { return s; }
const Names& same_names(const Names& l) { return l; }
const std::optional<Text>& same_maybe(const std::optional<Text>& o) { return o; }
const Entries& same_entries(const Entries& e) { return e; }
const Text& name_at(const Names& l, int i) { return *std::next(l.begin(), i); }
std::span<const int> head(const Ints& v, std::size_t n) { return std::span<const int>(v.data(), std::min(n, v.size())); }
std::span<const int> tail(std::span<const int> v) { return v.subspan(1); }
std::span<const int> listed(std::initializer_list<int> l) { return std::span<const int>(l.begin(), l.size()); }
std::span<const Text> texts(const std::vector<Text>& v) { return v; }
std::optional<int> find(const Ints& v, int x) {
    auto it = std::find(v.begin(), v.end(), x);
    return it == v.end() ? std::nullopt : std::optional<int>(int(it - v.begin()));
}
std::pair<const Text&, int> longer(const Text& a, const Text& b) {
    const Text& t = a.size() >= b.size() ? a : b;
    return std::pair<const Text&, int>(t, int(t.size()));
}
std::pair<const Text&, Text> with_upper(const Text& s) {
    Text u = s;
    for (char& c : u) c = char(std::toupper(static_cast<unsigned char>(c)));
    return std::pair<const Text&, Text>(s, u);
}
const Counts& put(Counts& m, const Text& key, int n) { m[key] = n; return m; }
std::string_view put_view(Counts& m, const Text& key, int n) { m[key] = n; return std::string_view(key.data(), key.size()); }
std::span<const int> grow_view(Ints& v, int x) { v.push_back(x); return std::span<const int>(v.data(), v.size()); }
template <class T> static const T* unreadable() { return reinterpret_cast<const T*>(std::uintptr_t(64)); }
const Counts& quiet_counts(const Counts& m, const std::function<int(int)>& f) noexcept {
    return f(1) == 0 ? *unreadable<Counts>() : m;
}
std::span<const int> quiet_head(const Ints& v, const std::function<int(int)>& f) noexcept {
    return std::span<const int>(f(1) == 0 ? unreadable<int>() : v.data(), v.size());
}
std::string_view quiet_view(const Text& s, const std::function<int(int)>& f) noexcept {
    return std::string_view(f(1) == 0 ? unreadable<char>() : s.data(), s.size());
}
const char* after_space(std::string_view s) { return s.data() + s.find(' ') + 1; }

const Text& checked(const Text& s, bool fail) {
    if (fail) throw std::invalid_argument("checked was told to fail");
    return s;
}
const Ints& grow(Ints& v, int x) { v.push_back(x); return v; }
const Ints& visit(const Ints& v, std::function<int(int)> f) {
    for (int x : v) f(x);
    return v;
}
Text joined(const Text& a, const Text& b) { return a + b; }

const std::string& greeting() {
    static const std::string s = "hello from a string the library keeps";
    return s;
}
const char* motto(int i) { return i > 0 ? "read it before it ends" : nullptr; }
const std::vector<int>& primes() {
    static const std::vector<int> v{2, 3, 5, 7};
    return v;
}
const Counts& table() {
    static const Counts m{{Text("one"), 1}, {Text("two"), 2}};
    return m;
}
std::span<const int> digits() {
    static const int d[] = {3, 1, 4, 1, 5};
    return d;
}
std::string_view slogan() { return "kept by the library"; }
std::optional<int> lucky(int i) { return i > 0 ? std::optional<int>(7) : std::nullopt; }

Named::Named(const Text& name) : name_(name) {}
Named::Named(const Named& o) : name_(o.name_) {}
Named::~Named() {}
const Text& Named::name() const { return name_; }
const char* Named::c_name() const { return name_.c_str(); }
Named make_named(const Text& name) { return Named(name); }

}  // namespace rr

extern "C" void rr_give_back(char* p) { rr::poison_give_back(p, std::strlen(p)); }
