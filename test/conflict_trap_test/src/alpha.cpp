#include "conflict_trap.h"

/* alpha's types, and the records both units share. */

extern "C" {

int ct_impl_sum(alpha::impl v) { return v.n_layer * 10 + v.n_head; }

int ct_holder_sum(Holder h) { return h.i.n_layer * 100 + h.i.n_head * 10 + h.k; }

int ct_alpha_kind(alpha::Kind k) { return static_cast<int>(k) + 40; }

int ct_duo_sum(Duo d) { return d.a + 2 * d.b; }

int ct_mode_value(alpha::Mode m) { return static_cast<int>(m) * 100 + 1; }

int ct_impl_ptr_sum(const alpha::impl *v) { return v->n_layer * 10 + v->n_head; }

}

int ct_duo_twice(Duo d)
{
    if (d.a < 0)
        throw 1;
    return (d.a + d.b) * 2;
}

/* One scope, two types (see beta.cpp): each unit's anonymous namespace is
   `(anonymous namespace)` to DWARF, so nothing tells its `ct_state` from the
   other's, as nothing tells two C files' `struct state`s apart. (At global
   scope the link would merge the two into one DWARF type: C++ types are merged
   by their mangled names, and the DWARF would then be wrong for one unit.) */
namespace {
struct ct_state { int a; int b; };                         /* 8 B; beta's is 16 */
struct ct_statebox { ct_state s; int k; };                 /* one type, holds ct_state */
enum ct_level : unsigned char { LEVEL_LOW = 0, LEVEL_HIGH = 1 };   /* 1 B; beta's is 4 */
enum ct_tone { TONE_A = 0, TONE_B = 1 };                   /* 4 B; beta's is 4 too */
}

extern "C" {
int ct_state_one(ct_state s) { return s.a * 10 + s.b; }
int ct_statebox_sum(ct_statebox b) { return b.s.a * 100 + b.s.b * 10 + b.k; }
int ct_level_a(ct_level l) { return static_cast<int>(l) + 50; }
int ct_tone_value(ct_tone t) { return static_cast<int>(t) * 100 + 3; }
}
