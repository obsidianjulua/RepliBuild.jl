/* Records of 16 bytes or less whose padding decides how they are passed by
 * value (test_padding_class_live.jl). On x86-64 SysV a record that small
 * travels in registers its MEMBERS pick, one per eight bytes, and padding
 * picks none:
 *
 *   struct fd   { float a; double b; };     XMM0, XMM1: the float has four
 *                                           bytes of padding beside it
 *   struct df   { double a; float b; };     XMM0, XMM1: padding at the end
 *   struct fp   { float a; void *b; };      XMM0, RDI
 *   struct tail { int a; char b[3]; char c; int : 7; };
 *                                           one register: no member is in
 *                                           the last four bytes
 *
 * A Julia struct that holds that padding as bytes passes those eight bytes
 * in a general register. The others have padding beside an integer, or
 * none, or are too large for registers: Julia and C agree on them.
 *
 * A union is bytes to Julia whatever it holds, so the same goes for it:
 *
 *   union fu    { float f; double d; };     XMM0
 *   union mixed { long long n; struct { long long a; float b; } s; };
 *                                           RDI, XMM0
 *   union iu    { int i; float f; };        RDI: an integer member wins
 *
 * Each function answers with its record's members as decimal digits. */
#ifndef PADDING_CLASS_PADS_H
#define PADDING_CLASS_PADS_H

struct fd { float a; double b; };
struct df { double a; float b; };
struct fp { float a; void *b; };
struct tail { int a; char b[3]; char c; int : 7; };
struct outer { struct fd inner; };

struct id { int a; double b; };
struct di { double a; int b; };
struct ff { float a; float b; };
struct big { float a; double b; double c; };

union fu { float f; double d; };
union mixed { long long n; struct { long long a; float b; } s; };
union iu { int i; float f; };

struct fd give_fd(float a, double b);
double take_fd(struct fd r);
double take_fd_ptr(const struct fd *r);
double take_df(struct df r);
double take_fp(struct fp r);
int take_tail(struct tail x, struct tail y);
double take_outer(struct outer o);
/* Variadic: `n` more ints follow. */
double take_fd_and(struct fd r, int n, ...);

double take_fu(union fu u);
union fu give_fu(double d);
double take_mixed(union mixed u);

/* A return whose spare eight bytes are padding alone: C leaves that register
 * unset, and nobody reads the padding. */
struct tail give_tail(int a, int c);
int take_iu(union iu u);
union iu give_iu(int i);
struct id give_id(int a, double b);
double take_id(struct id r);
struct di give_di(double a, int b);
double take_di(struct di r);
struct ff give_ff(float a, float b);
double take_ff(struct ff r);
struct big give_big(float a, double b, double c);
double take_big(struct big r);

#endif
