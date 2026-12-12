/* test_over_aligned_records_live.jl: see s.h. */
#include "s.h"
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#  include <malloc.h>
#endif

static unsigned misplaced;

static int off64(const void *p) {
    int r = (int)((uintptr_t)p % 64);
    if (r != 0) misplaced++;
    return r;
}

/* MinGW has no posix_memalign; its aligned allocation is the CRT's own. */
static int off16(const void *p) {
    int r = (int)((uintptr_t)p % 16);
    if (r != 0) misplaced++;
    return r;
}

int v16_set(V16 *v, double a, double b) RB_NOEXCEPT {
    int r = off16(v);
    v->a = a;
    v->b = b;
    return r;
}

int pair16_set(Pair16 *p, double a, double b) RB_NOEXCEPT { return v16_set(&p->v, a, b); }

int v16_touch(V16 *v, double a) { return v16_set(v, a, a); }

void v16_clear(V16 *v) RB_NOEXCEPT {
    double *d = (double *)__builtin_assume_aligned(v, 16);
    d[0] = 0;
    d[1] = 0;
}

State *state_new(void) RB_NOEXCEPT {
    void *p = NULL;
#ifdef _WIN32
    p = _aligned_malloc(sizeof(State), 64);
    if (p == NULL) return NULL;
#else
    if (posix_memalign(&p, 64, sizeof(State)) != 0) return NULL;
#endif
    memset(p, 0, sizeof(State));
    return (State *)p;
}

void state_free(State *s) RB_NOEXCEPT {
#ifdef _WIN32
    _aligned_free(s);
#else
    free(s);
#endif
}

int state_reset(State *s, uint64_t seed) RB_NOEXCEPT {
    int r = off64(s);
    for (int i = 0; i < 8; i++) s->acc[i] = seed + (uint64_t)i;
    s->total = seed;
    s->calls += 1;
    return r;
}

uint64_t state_total(const State *s) RB_NOEXCEPT { off64(s); return s->total; }

unsigned state_misplaced(void) RB_NOEXCEPT { return misplaced; }

int holder_reset(Holder *h, uint64_t seed) RB_NOEXCEPT { return state_reset(&h->s, seed); }

State state_make(uint64_t seed) RB_NOEXCEPT {
    State s;
    memset(&s, 0, sizeof s);
    state_reset(&s, seed);
    return s;
}

int state_touch(State *s, uint64_t seed) { return state_reset(s, seed); }

void state_clear(State *s) RB_NOEXCEPT {
    uint64_t *a = (uint64_t *)__builtin_assume_aligned(s, 64);
    for (int i = 0; i < 10; i++) a[i] = 0;
}
