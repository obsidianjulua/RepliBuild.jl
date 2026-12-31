#include "twins.h"
#include <stddef.h>

struct op__q { char c[3]; int kind; };
static struct op__q the_op;

struct pt_s pt_make(double d) { struct pt_s p; p.d = d; return p; }
double pt_get(struct pt_s p) { return p.d; }
struct pt__s pt_make_in(int i, int j, int k) { struct pt__s p; p.i = i; p.j = j; p.k = k; return p; }
int pt_get_in(struct pt__s p) { return p.i * 100 + p.j * 10 + p.k; }
int tie_get(struct tie__a a, struct tie_a_ b) { return a.i * 1000 + (int)b.d; }
int un_get(const union un_v *a, const union un__v *b) { return a->i * 1000 + b->s; }
struct op__q *op_open(int k) { the_op.kind = k; return &the_op; }
int op_kind(struct op__q *h) { return h->kind; }
double op_value(const struct op_q *p) { return p->d; }
int md_get(enum md_e a, enum md__e b) { return (int)a * 1000 + (int)b; }
enum md__e md_out(void) { return MD_OUT; }
int ev_get(enum ev a, enum ev_in b, enum one c) { return (int)a * 10000 + (int)b * 10 + (int)c; }
int in_get(const struct in_s *p) { return p->v.a; }
float in_get_in(const struct in__s *p) { return p->v.a; }
int lone_get(struct lone__s l, node n, enum solo__e e) { return l.v * 100 + n.v * 10 + (int)e; }
struct hold hold_make(void) {
    struct hold h;
    h.a.d = 2.5; h.b[0] = pt_make_in(1, 2, 3); h.b[1] = pt_make_in(4, 5, 6);
    h.h = op_open(7); h.m = MD_IN;
    return h;
}
int hold_get(const struct hold *h) { return (int)(h->a.d * 10) + h->b[1].k * 100 + (int)h->m * 1000; }

int size_of(int which) {
    switch (which) {
    case 0: return sizeof(struct pt_s);
    case 1: return sizeof(struct pt__s);
    case 2: return sizeof(struct tie__a);
    case 3: return sizeof(struct tie_a_);
    case 4: return sizeof(union un_v);
    case 5: return sizeof(union un__v);
    case 6: return sizeof(struct op_q);
    case 7: return sizeof(struct op__q);
    case 8: return sizeof(struct hold);
    default: return -1;
    }
}
int last_offset(int which) {
    switch (which) {
    case 0: return offsetof(struct pt_s, d);
    case 1: return offsetof(struct pt__s, k);
    case 7: return offsetof(struct op__q, kind);
    case 8: return offsetof(struct hold, m);
    default: return -1;
    }
}
