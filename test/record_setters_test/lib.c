#include "lib.h"
long long map_read(struct name_map m) { return m.id * 1000LL + (m.name ? m.name[0] : 0); }
double plain_read(const struct plain *p, int which) {
    return which == 0 ? p->type : which == 1 ? p->w : p->v[which - 2];
}
double holds_read(const struct holds *h, int which) { return which == 0 ? h->tag : plain_read(&h->p, which - 1); }
long long op_read(const struct op *o, int which) { return which == 0 ? o->type : o->imm; }
int tight_read(const struct tight *t, int which) { return which == 0 ? t->tag : t->type; }
int num_read(const union num *n) { return n->i; }
