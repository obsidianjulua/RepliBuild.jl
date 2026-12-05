// A library that takes, keeps, calls and returns std::function, for
// test_std_function_live.jl. Every way a library uses one: called during the
// call that passed it, kept and called later, called from another thread,
// copied, returned.
#pragma once
#include <functional>
#include <string>

namespace fnl {

struct Item {
    int id;
    double weight;
};
enum class Mode : unsigned char { Off, Slow, Fast };

// ── Called during the call: by value, by const&, by && ──────────────────────
int apply_value(std::function<int(int)> f, int x);
int apply_ref(const std::function<int(int)>& f, int x);
int apply_rvalue(std::function<int(int)>&& f, int x);

// ── Other signatures ────────────────────────────────────────────────────────
int run(const std::function<void()>& f, int n);
int each(const std::function<void(int)>& f, int n);
double fold(const std::function<double(double, double)>& f, double a, double b);
bool any_of(const std::function<bool(int)>& pred, int n);
unsigned long measure(const std::function<unsigned long(const char*)>& f, const char* s);
void scale(const std::function<void(float&, const float&)>& f, float* values, int n, float by);
int mode_of(const std::function<Mode(Mode)>& f, int m);
double visit(const std::function<double(const Item&, Item*)>& f, int id);
int spell(const std::function<int(const std::string&)>& f, const char* s);
int length_of(const std::string& s);

// ── Kept, and called later ──────────────────────────────────────────────────
void keep(const std::function<int(int)>& f, int copies);   // copies of f, kept
int kept();
int call_kept(int i, int x);
void drop_one();
void drop_all();
int call_kept_twice(int x);                                 // kept[0](kept[0](x))
int triple(int x);                                          // for a Julia function to call back into

// ── What a C++ exception can and cannot leave ───────────────────────────────
int apply_guarded(const std::function<int(int)>& f, int x); // a local object is alive across the call
int guards_ended();
int apply_caught(const std::function<int(int)>& f, int x);  // catches everything, answers -1
int apply_noexcept(const std::function<int(int)>& f, int x) noexcept;

// ── Threads ─────────────────────────────────────────────────────────────────
int apply_thread(const std::function<int(int)>& f, int n);  // f called on a new thread; the caller waits
void call_kept_detached(int n);                             // kept[0] called on a thread that outlives the call
int detached_done();
int detached_result();
void drop_all_on_thread();                                  // the last copies are destroyed on another thread

// ── Returned ────────────────────────────────────────────────────────────────
std::function<int(int)> adder(int k);
std::function<int(int)> empty();
const std::function<int(int)>* twice();
std::function<int(int)> kept_copy(int i);
std::function<int(int)> thrower();
int made_alive();                                           // adder's closures alive

// ── Text: a std::string in the function's own call ──────────────────────────
typedef std::function<std::string(const std::string&)> TextFn;
std::string decorate(const TextFn& f, const std::string& s);            // "<" + f(s) + ">"
std::string repeat_text(std::function<std::string(std::string, int)> f, const std::string& s, int n);  // f(s, n)
int consume(const std::function<void(std::string&&)>& f, const char* s);  // f(std::string(s)); the length handed over
int fill_text(const std::function<void(std::string&)>& f);              // f writes the string it is given; its length after
void set_text(std::string& s, const char* v);                           // for a function given a string to write
std::string decorate_noexcept(const TextFn& f, const std::string& s) noexcept;
void keep_text(TextFn f);                                               // kept
std::string call_kept_text(const std::string& s);                       // ...and called later
void drop_text();
std::string text_on_thread(const TextFn& f, int n);                     // f called n times on a new thread; the results joined
TextFn shouter();                                                       // upper case, and "!"
TextFn suffixer(const std::string& suffix);                             // s + suffix
std::function<std::string(std::string, int)> repeater();
std::function<int(const std::string&)> counter();                       // the string's size
TextFn text_thrower();

// ── Overloads ───────────────────────────────────────────────────────────────
int pick(std::function<int(int)> f);                        // f(1)
int pick(int x);                                            // -x
int choose(const std::function<int(int)>& f);               // f(10)
int choose(const Item* item);                               // item->id

// ── Signatures the wrapper does not carry ───────────────────────────────────
int with_record(const std::function<int(Item)>& f);
int with_long_double(const std::function<long double(long double)>& f);

Item item(int id);

}  // namespace fnl
