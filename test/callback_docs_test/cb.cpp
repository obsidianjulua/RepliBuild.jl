#include "cb.h"
static int twice(int x) { return 2 * x; }
int run_tick(tick_fn tick) { tick(); tick(); return 2; }
int run_addr(addr_cb cb) { struct sockaddr a = {0}; a.sa_family = 9; return cb(&a, 1); }
int run_byte(byte_fn byte, void *user) { return byte(250, user); }
int run_visit(void (*visit)(struct item *it, int at), int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) { struct item it = {i, 0.5}; visit(&it, i); sum += it.id; }
    return sum;
}
int run_nested(int (*outer)(int (*inner)(int), int), int x) { return outer(twice, x); }
int run_mode(enum mode (*pick)(enum mode, const char *)) { return pick(MODE_ON, "m"); }
unsigned run_pos(struct pos (*step)(struct pos at, unsigned by)) {
    struct pos p = {3, 4};
    p = step(p, 10);
    return p.row * 100 + p.col;
}
int run_logger(int (*logger)(const char *, ...)) { return logger("%d", 7); }
int run_tight(int (*take)(struct tight)) { struct tight t = {1, {2, 3}}; return take(t); }
int run_tight_back(struct tight (*give)(int)) { struct tight t = give(4); return t.v[1]; }
int feed(struct input in) {
    struct pos p = {7, 9};
    unsigned got = 0;
    const char *s = in.read(in.user, 5, p, &got);
    in.done();
    return got == 3 ? s[2] : -1;
}
int run_table(const struct handlers *h) { return h->table[0](1000) + h->table[1](20000); }
int run_held(const struct held *h) { struct item a = {1, 2.0}, b = {40, 3.0}; return h->cmp(&a, &b); }
int run_slot(const union slot *s) { return s->call(21); }
int run_flagged(const struct flagged *f) { return f->level_of(f->level); }
int plain_a(struct plain p) { return p.a; }

// A base's callback is a field of the derived record, and a reference is the
// address C++ passes.
struct Base { int (*first)(int); };
struct Derived : Base { int (*second)(const item &, int &); };
int run_derived(const Derived &d) { item it = {6, 1.5}; int out = 0; return d.first(1) + d.second(it, out) + out; }
