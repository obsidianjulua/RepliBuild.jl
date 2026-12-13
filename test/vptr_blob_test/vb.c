/* test_vptr_blob_live.jl, the C half: clang takes `$` in an identifier, and
 * a packed struct is a byte blob to the C wrapper too. */
#include <stdlib.h>

struct __attribute__((packed)) P {
    char c;
    int x$y;
};

struct P *make_p(void) {
    struct P *p = malloc(sizeof *p);
    p->c = 2;
    p->x$y = 9;
    return p;
}
int p_xy(const struct P *p) { return p->x$y; }
void free_p(struct P *p) { free(p); }
