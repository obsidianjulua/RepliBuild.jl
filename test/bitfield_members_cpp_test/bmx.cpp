#include "bmx.h"

int Rec::count = 77;
Rec bmx_make() {
    Rec r{7, {1, 2, 3}, Kind::Node, {4, 5}, 0.5, "node", {}, {5, true}, true, 9, false};
    r.n.d = 2.5;
    return r;
}
void bmx_set_on(Rec &r, int v) { r.on = v; r.wide = v; }
int bmx_on(const Rec &r) { return r.on; }
int bmx_wide(const Rec &r) { return r.wide; }
int bmx_depth(const Rec &r) { return r.depth; }
int bmx_symbol(const Rec &r) { return r.symbol; }
int bmx_ids(const Rec &r, int i) { return r.ids[i]; }
int bmx_kind(const Rec &r) { return static_cast<int>(r.kind); }
int bmx_at(const Rec &r) { return r.at.row * 100 + r.at.col; }
double bmx_weight(const Rec &r) { return r.weight; }
char bmx_name0(const Rec &r) { return r.name[0]; }
double bmx_num(const Rec &r) { return r.n.d; }
int bmx_tiny(const Rec &r) { return r.tiny.lo + 10 * r.tiny.hi; }
int bmx_plain(const Holder &h) { return h.plain; }
void bmx_fill(Holder *h) { h->plain = 3; }
