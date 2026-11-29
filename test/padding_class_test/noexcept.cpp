// test_cpp_padding_class_live.jl compiles this beside pads.cpp (the C++ build
// of this fixture), and no other test does. `noexcept` twins of pads.h's
// functions: a C++ function that cannot throw is a plain `ccall` when the
// records it crosses allow one, so these are the ones the C++ wrapper's
// padding question decides (pads.cpp's own functions may throw and always
// take their thunks).
#include "pads.h"

/* The record held in an array, and a union held by value. */
struct fd_in_array { struct fd v[1]; };
struct holds_fu { union fu u; };

struct fd give_fd_nx(float a, double b) noexcept { struct fd r; r.a = a; r.b = b; return r; }
double take_fd_nx(struct fd r) noexcept { return 10 * r.a + r.b; }
double take_df_nx(struct df r) noexcept { return 10 * r.a + r.b; }
double take_fp_nx(struct fp r) noexcept { return 10 * r.a + (r.b != 0); }
int take_tail_nx(struct tail x, struct tail y) noexcept { return 100 * x.a + 10 * y.a + y.c; }
struct tail give_tail_nx(int a, int c) noexcept
{
    struct tail r;
    r.a = a;
    r.b[0] = r.b[1] = r.b[2] = 0;
    r.c = (char)c;
    return r;
}
double take_outer_nx(struct outer o) noexcept { return 10 * o.inner.a + o.inner.b; }
struct outer give_outer_nx(float a, double b) noexcept { struct outer o; o.inner.a = a; o.inner.b = b; return o; }
double take_fd_in_array_nx(struct fd_in_array x) noexcept { return 10 * x.v[0].a + x.v[0].b; }

double take_fu_nx(union fu u) noexcept { return 2 * u.d; }
union fu give_fu_nx(double d) noexcept { union fu u; u.d = d; return u; }
double take_mixed_nx(union mixed u) noexcept { return 10 * u.s.a + u.s.b; }
int take_iu_nx(union iu u) noexcept { return u.i + 1; }
double take_holds_fu_nx(struct holds_fu h) noexcept { return 2 * h.u.d; }

/* Records Julia and C agree on: a plain `ccall` when `noexcept`. */
struct id give_id_nx(int a, double b) noexcept { struct id r; r.a = a; r.b = b; return r; }
double take_id_nx(struct id r) noexcept { return 10 * r.a + r.b; }
struct di give_di_nx(double a, int b) noexcept { struct di r; r.a = a; r.b = b; return r; }
double take_di_nx(struct di r) noexcept { return 10 * r.a + r.b; }
struct ff give_ff_nx(float a, float b) noexcept { struct ff r; r.a = a; r.b = b; return r; }
double take_ff_nx(struct ff r) noexcept { return 10 * r.a + r.b; }
struct big give_big_nx(float a, double b, double c) noexcept { struct big r; r.a = a; r.b = b; r.c = c; return r; }
double take_big_nx(struct big r) noexcept { return 100 * r.a + 10 * r.b + r.c; }
