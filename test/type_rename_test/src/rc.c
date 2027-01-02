#include "rc.h"

struct rc_handle { int id; };
static struct rc_handle the_handle;
rc_loop_t rc_loop_make(int ticks) { rc_loop_t l = { ticks, ticks / 2.0 }; return l; }
int rc_loop_ticks(const rc_loop_t *l) { return l->ticks; }
enum rc_kind rc_kind_other(enum rc_kind k) { return k == RC_ONE ? RC_TWO : RC_ONE; }
union rc_any rc_any_of(double d) { union rc_any a; a.d = d; return a; }
double rc_any_d(const union rc_any *a) { return a->d; }
rc_handle *rc_open(int id) { the_handle.id = id; return &the_handle; }
int rc_id(rc_handle *h) { return h->id; }
int rc_node_sum(const struct rc_node *n) { int t = 0; for (; n; n = n->next) t += n->value; return t; }
int rc_holder_sum(struct rc_holder h) { return h.loop.ticks + (int)h.kind; }
