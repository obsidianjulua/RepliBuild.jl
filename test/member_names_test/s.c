/* test_member_offset_names_live.jl */
#include "s.h"

static struct S the_s = {7, 2.5, 'x', 9};

const struct S *s_get(void) RB_NOEXCEPT { return &the_s; }

int s_sum(const struct S *s, const union U *u) RB_NOEXCEPT {
    return s->type + s->plain + (int)s->function + u->type;
}
