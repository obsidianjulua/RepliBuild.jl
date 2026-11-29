/* test_padding_class_live.jl; see pads.h. */
#include "pads.h"
#include <stdarg.h>

struct fd give_fd(float a, double b) { struct fd r; r.a = a; r.b = b; return r; }
double take_fd(struct fd r) { return 10 * r.a + r.b; }
double take_fd_ptr(const struct fd *r) { return 10 * r->a + r->b; }
double take_df(struct df r) { return 10 * r.a + r.b; }
double take_fp(struct fp r) { return 10 * r.a + (r.b != 0); }
int take_tail(struct tail x, struct tail y) { return 100 * x.a + 10 * y.a + y.c; }
double take_outer(struct outer o) { return 10 * o.inner.a + o.inner.b; }
double take_fd_and(struct fd r, int n, ...)
{
    va_list ap;
    double total = 10 * r.a + r.b;
    va_start(ap, n);
    for (int i = 0; i < n; i++) total += va_arg(ap, int);
    va_end(ap);
    return total;
}

double take_fu(union fu u) { return 2 * u.d; }
union fu give_fu(double d) { union fu u; u.d = d; return u; }
double take_mixed(union mixed u) { return 10 * u.s.a + u.s.b; }

struct tail give_tail(int a, int c)
{
    struct tail r;
    r.a = a;
    r.b[0] = r.b[1] = r.b[2] = 0;
    r.c = (char)c;
    return r;
}
int take_iu(union iu u) { return u.i + 1; }
union iu give_iu(int i) { union iu u; u.i = i; return u; }
struct id give_id(int a, double b) { struct id r; r.a = a; r.b = b; return r; }
double take_id(struct id r) { return 10 * r.a + r.b; }
struct di give_di(double a, int b) { struct di r; r.a = a; r.b = b; return r; }
double take_di(struct di r) { return 10 * r.a + r.b; }
struct ff give_ff(float a, float b) { struct ff r; r.a = a; r.b = b; return r; }
double take_ff(struct ff r) { return 10 * r.a + r.b; }
struct big give_big(float a, double b, double c) { struct big r; r.a = a; r.b = b; r.c = c; return r; }
double take_big(struct big r) { return 100 * r.a + 10 * r.b + r.c; }
