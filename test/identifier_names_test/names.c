/* test_identifier_names_live.jl; see names.h. */
#include "names.h"
#include <string.h>

Kind kind_next(Kind k) IN_NOEXCEPT { return (Kind)(((int)k + 1) % 4); }

enum quote quote_after(enum quote q) IN_NOEXCEPT
{
    return q == QUOTE_A ? QUOTE_B : q == QUOTE_B ? QUOTE_C : QUOTE_A;
}
macro mode_or(macro a, macro b) IN_NOEXCEPT { return (macro)((int)a | (int)b); }
enum __ under_of(int n) IN_NOEXCEPT { return (enum __)n; }

struct Tuple tuple_make(int a, int b) IN_NOEXCEPT
{
    struct Tuple t;
    t.a = a;
    t.b = b;
    return t;
}
int tuple_sum(struct Tuple t) IN_NOEXCEPT { return 10 * t.a + t.b; }

int identity_v(const struct _check_build_identity *c) IN_NOEXCEPT { return c->v + 1; }
int cglobal_n(struct cglobal g) IN_NOEXCEPT { return 2 * g.n; }

struct padded padded_make(int a, int b, int c) IN_NOEXCEPT
{
    struct padded p;
    memset(&p, 0, sizeof p);
    p._pad_0 = (char)a;
    p._pad_tail = b;
    p.baremodule = (char)c;
    return p;
}
int padded_sum(struct padded p) IN_NOEXCEPT { return 100 * p._pad_0 + 10 * p._pad_tail + p.baremodule; }

struct holder holder_make(int bits, int i, enum quote q) IN_NOEXCEPT
{
    struct holder h;
    memset(&h, 0, sizeof h);
    h.bits = (unsigned)bits;
    h.zero.i = i;
    h.q = q;
    return h;
}
int holder_sum(const struct holder *h) IN_NOEXCEPT { return 100 * (int)h->bits + 10 * h->zero.i + (int)h->q; }

struct keeps keeps_make(int n, int i) IN_NOEXCEPT
{
    struct keeps k;
    memset(&k, 0, sizeof k);
    k.n = n;
    k.zero.i = i;
    return k;
}
int keeps_sum(const struct keeps *k) IN_NOEXCEPT { return 10 * k->n + k->zero.i; }

struct anon anon_make(long first, float a, int b) IN_NOEXCEPT
{
    struct anon r;
    memset(&r, 0, sizeof r);
    r._anon1[0] = first;
    r._anon1[1] = first + 1;
    r.a = a;
    r.b = (unsigned short)b;
    return r;
}
