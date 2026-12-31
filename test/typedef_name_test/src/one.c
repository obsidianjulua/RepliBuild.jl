#include "names.h"

typedef struct left_s side_t;                 /* another type in two.c */
typedef struct taken_s taken;                 /* a function in two.c */

tick_t tick_make(int a, double b) { tick_t t; t.a = a; t.b = b; return t; }
int tick_init(tick_t *t) { t->a = 1; t->b = 2; return 0; }
double tick_sum(clock_tick t) { return t.a + t.b; }
double tick_peek(fixed_tick *t) { return (double)(t->a * 100) + t->b; }
double tick_ptr_sum(tick_ptr t) { return t->a + t->b; }
double tick_one_sum(tick_one t) { return t[0].a + t[0].b; }
double val_get(const val_t *v) { return v->d; }
mode_kind mode_next(mode_kind m) { return m == MODE_ON ? MODE_OFF : MODE_ON; }
couple_t couple_swap(couple_t c) { pair_t p; p.x = c.y; p.y = c.x; return p; }
int dict_n(const Dict *d) { return d->n; }
int real_tag(const real_box *r) { return r->tag; }
int left_get(const side_t *p) { return p->l; }
int taken_get(const taken *p) { return p->t; }
