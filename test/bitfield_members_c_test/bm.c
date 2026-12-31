#include "bm.h"

struct flags bm_flags(int v) { struct flags f = {0}; f.on = v; f.last = v; return f; }
int bm_on(struct flags f) { return f.on; }
int bm_last(struct flags f) { return f.last; }
int bm_level(struct flags f) { return f.level; }
int bm_delta(struct flags f) { return f.delta; }

static int a = 41, b = 42;
struct rec bm_make(void) {
    struct rec r = {7, {1, 2, 3}, K_NODE, {4, 5}, 0.5, "node", {&a, &b}, {.d = 2.5}, {1, 5, 0, -3}, 'q', 1, 9};
    return r;
}
int bm_symbol(struct rec r) { return r.symbol; }
int bm_ids(struct rec r, int i) { return r.ids[i]; }
int bm_kind(struct rec r) { return r.kind; }
int bm_at(struct rec r) { return r.at.row * 100 + r.at.col; }
double bm_weight(struct rec r) { return r.weight; }
const char *bm_name(struct rec r) { return r.name; }
int bm_slot(struct rec r, int i) { return *r.slots[i]; }
double bm_num(struct rec r) { return r.n.d; }
int bm_inner(struct rec r) { return r.inner.on + 10 * r.inner.level; }
int bm_type(struct rec r) { return r.type; }
int bm_bits(struct rec r) { return r.visible + 10 * r.depth; }
int get_cells(struct rec2 r) { return r.cells[0] + r.cells[1]; }
