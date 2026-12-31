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
int fill_buffer(Named& n) { char* p = n.buffer(); if (!p) return -1; *p = 'x'; return 1; }
int first_byte(const Named& n) { const unsigned char* p = n.bytes(); return p ? *p : -1; }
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

Filter::~Filter() {}
std::string build(const Filter& f, int n, const std::string& start) { std::string s = start; f.create(n, &s); s += '|'; return s; }
std::string build_none(const Filter& f) { f.create(0, nullptr); return "returned"; }
std::string shortened(const Filter& f, const std::string& start) { std::string s = start; f.shorten(s); return s; }
void append_twice(std::string* dst, int n) { *dst += std::to_string(n) + std::to_string(n); }
std::string filled(const std::function<void(std::string&)>& f, const std::string& start) { std::string s = start; f(s); return s; }

Logger::~Logger() {}
static void log_args(Logger& l, const char* format, ...) {
    std::va_list ap;
    va_start(ap, format);
    l.logv(format, ap);
    va_end(ap);
}
static int first_args(Logger* l, ...) {
    std::va_list ap;
    va_start(ap, l);
    int r = l->first(ap);
    va_end(ap);
    return r;
}
void log_line(Logger& l, int n, double x, const std::string& s) { log_args(l, "n=%d x=%.2f s=%s", n, x, s.c_str()); }
int first_of(Logger& l, int n) { return first_args(&l, n); }
int reader_base(const Reader& r) { return r.base; }

}  // namespace ot
