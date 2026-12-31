#include "names.h"

typedef struct right_s side_t;                /* another type in one.c */

static int ghost_storage;
ghost_t *ghost_get(void) { return (ghost_t *)&ghost_storage; }
int ghost_is(ghost_t *g) { return (void *)g == (void *)&ghost_storage; }
double right_get(const side_t *p) { return p->r - p->s; }

#ifdef __cplusplus
extern "C"
#endif
int taken(int x) { return x + 1; }            /* a typedef in one.c */

int size_of(int which) {
    switch (which) {
    case 0: return (int)sizeof(tick_t);
    case 1: return (int)sizeof(val_t);
    case 2: return (int)sizeof(couple_t);
    case 3: return (int)sizeof(real_box);
    case 4: return (int)((char *)&((tick_t *)0)->b - (char *)0);
    default: return -1;
    }
}
