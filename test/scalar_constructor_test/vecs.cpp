#include "vecs.h"
#include <string.h>
float vec_sum(const Vec3 *v) { return v->x + 10 * v->y + 100 * v->z; }
float quad_sum(const Quad *v) { return v->r + 10 * v->g + 100 * v->b + 1000 * v->a; }
int mixed_ok(const Mixed *m) { return m->kind == KIND_B && m->lo == 3 && m->hi == -4 && strcmp(m->text, "mov") == 0; }
double packed_sum(const Packed *p) { return p->tag + 10 * p->value + p->weight; }
float plain_sum(const Plain3 *v) { return v->x + 10 * v->y + 100 * v->z; }
int either_kind(const Either *e) { return e->kind; }
float part_x(const Part *p) { return p->x; }
int taken(int x, int y) { return x - y; }
int taken_sum(const struct taken *t) { return t->x + 10 * t->y; }
