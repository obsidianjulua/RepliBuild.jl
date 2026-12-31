#include "ot.hpp"
#include <atomic>
#include <cstdlib>
#include <thread>
#include <vector>

namespace ot {

static const char* kept = nullptr;
static std::function<const char*(int)> kept_function;
static std::string text(const char* p) { return p ? p : "(null)"; }

Named::~Named() {}
std::string greet(const Named& n) { return "hello " + text(n.name()); }
bool same_address(const Named& n) { const char* a = n.name(); return a == n.name(); }
void keep_name(const Named& n) { kept = n.name(); }
std::string kept_name() { return text(kept); }
std::string both_labels(Named& n, int a, int b) {
    const char* x = n.label(a);
    const char* y = n.label(b);
    return text(x) + "," + text(y);
}
int race_labels(Named& n, int threads, int rounds) {
    std::atomic<int> bad{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t)
        ts.emplace_back([&, t] {
            for (int i = 0; i < rounds; ++i) {
                int id = (i * 7 + t) % 50;
                const char* p = n.label(id);
                std::this_thread::yield();
                if (!p || std::atoi(p) != id) ++bad;
            }
        });
    for (auto& t : ts) t.join();
    return bad;
}
std::string call_text(const std::function<const char*(int)>& f, int v) { return text(f(v)); }
void keep_text_function(std::function<const char*(int)> f) { kept_function = std::move(f); }
std::string kept_function_labels(int a, int b) {
    const char* x = kept_function(a);
    const char* y = kept_function(b);
    return text(x) + "," + text(y);
}
void drop_text_function() { kept_function = nullptr; }

}  // namespace ot
