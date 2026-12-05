#include "fn.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fnl {

typedef std::function<int(int)> F;

int apply_value(F f, int x) { return f(x); }
int apply_ref(const F& f, int x) { return f(x); }
int apply_rvalue(F&& f, int x) { F mine = std::move(f); return mine(x); }

int run(const std::function<void()>& f, int n) { for (int i = 0; i < n; i++) f(); return n; }
int each(const std::function<void(int)>& f, int n) { for (int i = 0; i < n; i++) f(i); return n; }
double fold(const std::function<double(double, double)>& f, double a, double b) { return f(a, b); }
bool any_of(const std::function<bool(int)>& pred, int n) {
    for (int i = 0; i < n; i++) if (pred(i)) return true;
    return false;
}
unsigned long measure(const std::function<unsigned long(const char*)>& f, const char* s) { return f(s); }
void scale(const std::function<void(float&, const float&)>& f, float* values, int n, float by) {
    for (int i = 0; i < n; i++) f(values[i], by);
}
int mode_of(const std::function<Mode(Mode)>& f, int m) { return (int)f((Mode)m); }
double visit(const std::function<double(const Item&, Item*)>& f, int id) {
    Item in{id, id * 1.5}, out{0, 0.0};
    double r = f(in, &out);
    return r + out.id + out.weight;
}
int spell(const std::function<int(const std::string&)>& f, const char* s) { return f(std::string(s)); }
int length_of(const std::string& s) { return (int)s.size(); }

static std::vector<F> g_kept;
void keep(const F& f, int copies) { for (int i = 0; i < copies; i++) g_kept.push_back(f); }
int kept() { return (int)g_kept.size(); }
int call_kept(int i, int x) { return g_kept.at(i)(x); }
void drop_one() { g_kept.pop_back(); }
void drop_all() { g_kept.clear(); g_kept.shrink_to_fit(); }
int call_kept_twice(int x) { return g_kept.at(0)(g_kept.at(0)(x)); }
int triple(int x) { return 3 * x; }

std::string decorate(const TextFn& f, const std::string& s) { return "<" + f(s) + ">"; }
std::string repeat_text(std::function<std::string(std::string, int)> f, const std::string& s, int n) { return f(s, n); }
int consume(const std::function<void(std::string&&)>& f, const char* s) {
    std::string mine(s);
    int n = (int)mine.size();
    f(std::move(mine));
    return n;
}
int fill_text(const std::function<void(std::string&)>& f) { std::string s; f(s); return (int)s.size(); }
void set_text(std::string& s, const char* v) { s = v; }
std::string decorate_noexcept(const TextFn& f, const std::string& s) noexcept { return "<" + f(s) + ">"; }
static TextFn g_text;
void keep_text(TextFn f) { g_text = std::move(f); }
std::string call_kept_text(const std::string& s) { return g_text(s); }
void drop_text() { g_text = nullptr; }
std::string text_on_thread(const TextFn& f, int n) {
    std::string out;
    std::thread t([&] { for (int i = 0; i < n; i++) out += f(std::to_string(i)); });
    t.join();
    return out;
}
TextFn shouter() {
    return [](const std::string& s) {
        std::string up(s);
        for (char& c : up) if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        return up + "!";
    };
}
TextFn suffixer(const std::string& suffix) { return [suffix](const std::string& s) { return s + suffix; }; }
std::function<std::string(std::string, int)> repeater() {
    return [](std::string s, int n) { std::string out; for (int i = 0; i < n; i++) out += s; return out; };
}
std::function<int(const std::string&)> counter() { return [](const std::string& s) { return (int)s.size(); }; }
TextFn text_thrower() {
    return [](const std::string& s) -> std::string { throw std::runtime_error("text_thrower was given " + s); };
}

static int g_guards = 0;
struct Guard { ~Guard() { ++g_guards; } };
int apply_guarded(const F& f, int x) { Guard g; return f(x) + 1; }
int guards_ended() { return g_guards; }
int apply_caught(const F& f, int x) { try { return f(x); } catch (...) { return -1; } }
int apply_noexcept(const F& f, int x) noexcept { return f(x) + f(x + 1); }

int apply_thread(const F& f, int n) {
    int acc = 0;
    std::thread t([&] { for (int i = 0; i < n; i++) acc += f(i); });
    t.join();
    return acc;
}
static std::atomic<int> g_done{0};
static std::atomic<int> g_result{0};
void call_kept_detached(int n) {
    g_done = 0;
    std::thread([n] {
        int acc = 0;
        for (int i = 0; i < n; i++) acc += g_kept.at(0)(i);
        g_result = acc;
        g_done = 1;
    }).detach();
}
int detached_done() { return g_done.load(); }
int detached_result() { return g_result.load(); }
void drop_all_on_thread() { std::thread([] { drop_all(); }).join(); }

static std::atomic<int> g_made{0};
struct Counted {
    int k;
    explicit Counted(int k) : k(k) { ++g_made; }
    Counted(const Counted& o) : k(o.k) { ++g_made; }
    ~Counted() { --g_made; }
    int operator()(int x) const { return x + k; }
};
F adder(int k) { return F(Counted(k)); }
F empty() { return F(); }
static F g_twice = [](int x) { return 2 * x; };
const F* twice() { return &g_twice; }
F kept_copy(int i) { return g_kept.at(i); }
F thrower() { return [](int x) -> int { throw std::runtime_error("thrower was called with " + std::to_string(x)); }; }
int made_alive() { return g_made.load(); }

int pick(F f) { return f(1); }
int pick(int x) { return -x; }
int choose(const F& f) { return f(10); }
int choose(const Item* item) { return item->id; }

int with_record(const std::function<int(Item)>& f) { return f(Item{4, 0.5}); }
int with_long_double(const std::function<long double(long double)>& f) { return (int)f(2.0L); }

Item item(int id) { return Item{id, id * 0.25}; }

}  // namespace fnl
