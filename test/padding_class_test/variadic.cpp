// test_cpp_varargs_byvalue_live.jl compiles this beside pads.cpp (the C++
// build of this fixture), and no other test does. Variadic functions whose
// fixed arguments are scalars or addresses, which a C++ wrapper calls with a
// plain `@ccall`, and ones that cross a record by value, which it refuses: no
// thunk makes a variadic call. pads.c's `take_fd_and` is the first of those.
#include "pads.h"
#include <cstdarg>

static double sum_rest(double total, int n, va_list ap)
{
    for (int i = 0; i < n; i++) total += va_arg(ap, int);
    return total;
}

/* Scalars only: called. */
double sum_ints(int n, ...)
{
    va_list ap;
    va_start(ap, n);
    double total = sum_rest(0, n, ap);
    va_end(ap);
    return total;
}

/* The record through a pointer: called. */
double take_fd_ptr_and(const struct fd *r, int n, ...)
{
    va_list ap;
    va_start(ap, n);
    double total = sum_rest(10 * r->a + r->b, n, ap);
    va_end(ap);
    return total;
}

/* A record with no padding beside its float: a plain call would carry it,
 * and the variadic path refuses it all the same. */
double take_id_and(struct id r, int n, ...)
{
    va_list ap;
    va_start(ap, n);
    double total = sum_rest(10 * r.a + r.b, n, ap);
    va_end(ap);
    return total;
}

/* A union, and a record returned. */
double take_fu_and(union fu u, int n, ...)
{
    va_list ap;
    va_start(ap, n);
    double total = sum_rest(2 * u.d, n, ap);
    va_end(ap);
    return total;
}

struct fd give_fd_and(int n, ...)
{
    va_list ap;
    va_start(ap, n);
    struct fd r;
    r.a = 1.5f;
    r.b = sum_rest(0, n, ap);
    va_end(ap);
    return r;
}
