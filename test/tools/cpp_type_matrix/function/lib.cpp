#include <functional>
int fn_apply(std::function<int(int)> f, int x) { return f(x); }
int fn_apply_ref(const std::function<int(int)>& f, int x) { return f(x); }
std::function<int(int)> fn_adder(int k) { return [k](int x) { return x + k; }; }
int fn_empty(const std::function<int(int)>& f) { return f ? 0 : 1; }
int fn_each(const std::function<void(int)>& f, int n) { for (int i = 0; i < n; i++) f(i); return n; }
double fn_fold(const std::function<double(double, double)>& f, double a, double b) { return f(a, b); }
// One the library owns, handed out by address: what a std::function parameter
// can be given until a wrapper can make one.
static std::function<int(int)> g_twice = [](int x) { return 2 * x; };
const std::function<int(int)>* fn_twice() { return &g_twice; }
// An empty one, and one the library keeps and calls after the call that passed it.
std::function<int(int)> fn_none() { return {}; }
static std::function<int(int)> g_kept;
void fn_keep(std::function<int(int)> f) { g_kept = std::move(f); }
int fn_call_kept(int x) { return g_kept(x); }
void fn_drop() { g_kept = nullptr; }
typedef int (*plain_cb)(int);
int fn_plain(plain_cb f, int x) { return f(x); }
