// Fixture for test_underscore_names_live.jl: C++ names that differ only in
// underscores (2026-12-12). The curated name derivation collapses `__` and
// strips a trailing `_`, so each pair below came out as one Julia name and the
// wrapper kept one of the two functions. Every function returns a value that
// says which one ran.
#pragma once

namespace us {

// A public member and its protected helper of the same name with a trailing
// underscore, as spdlog writes `logger::flush()` and `logger::flush_()`, each
// with an overload.
class Pump {
public:
    Pump();
    int flush();            // counts, then 1000 + flush_()
    int flush(int by);      // counts, then 2000 + flush_(by)
    int flush_calls() const;
    int drain_();           // no sibling: keeps the name it always had
protected:
    int flush_();           // ++work_
    int flush_(int by);     // work_ += by
private:
    int calls_;
    int work_;
};

// Free functions told apart by leading underscores only.
int thread_id();            // 1
int _thread_id();           // 2
int __thread_id();          // 3

int lone_();                // no sibling: 42

// Two functions with a trailing underscore and no plain sibling: their old
// shared name `us_g` was one of them, picked by sort order. Now neither.
int g_();                   // 5
int g__();                  // 6

// A C string and its helper of another signature: the helper also answers to
// the old shared name, and so does its `_ptr` sibling.
const char* label();        // "plain"
const char* label_(int n);  // "helper"

// A template's instance beside a function whose name its spelling makes:
// both are `us_get_bool`, and the name is `get_bool`'s, its own spelling.
template <typename T> int get();
template <> int get<bool>();    // 11
int get_bool();                 // 12

} // namespace us

// A class made by a factory, so its methods also get proxies of their short
// names. Global, with its factory and deleter: that is what makes one.
class Valve {
public:
    int vent();             // 10 + state
    int vent_();            // 20 + state
    int state;
};
Valve* create_valve(int state);
void destroy_valve(Valve* v);

extern "C" {
int c_tick(void);           // 100
int c_tick_(int by);        // 200 + by: another signature, so the old name keeps it too
}
