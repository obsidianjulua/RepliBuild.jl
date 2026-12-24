#include "refs.hpp"

#include <atomic>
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

Named::Named(const Text& name) : name_(name) {}
Named::Named(const Named& o) : name_(o.name_) {}
Named::~Named() {}
const Text& Named::name() const { return name_; }
const char* Named::c_name() const { return name_.c_str(); }
Named make_named(const Text& name) { return Named(name); }

}  // namespace rr

extern "C" void rr_give_back(char* p) { rr::poison_give_back(p, std::strlen(p)); }
