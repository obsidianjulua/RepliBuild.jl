#include "mt.hpp"
#include <utility>

namespace mt {

int g_made = 0;
int g_ended = 0;
int g_copied = 0;
int made() { return g_made; }
int ended() { return g_ended; }
int copied() { return g_copied; }
int live() { return g_made - g_ended; }

// One of each, destroyed at exit: the library defines the destructors. No
// function here copies either class.
static Cb g_kept;
static Label g_last;

Cb make_cb(int k) {
    Cb c;
    c.f = [k](int x) { return k * x; };
    c.c.n = k;
    return c;
}

Label make_label(int v, const char* text) {
    Label l;
    l.text = text;
    l.c.n = v;
    l.v = v;
    return l;
}

int run_cb(Cb c, int x) { return c.f ? c.f(x) : -1; }

int label_sum(Label l) {
    int r = l.v + static_cast<int>(l.text.size()) + l.c.n;
    g_last.v = r;
    return r;
}

bool keep_cb(Cb c) {
    if (!c.f) return false;
    g_kept = std::move(c);
    return true;
}

int call_kept(int x) { return g_kept.f ? g_kept.f(x) : -1; }

}  // namespace mt
