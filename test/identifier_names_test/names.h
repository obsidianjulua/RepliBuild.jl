/* Enums, enumerators, records and members named with words Julia, or a
 * generated wrapper, already has a use for (test_identifier_names_live.jl).
 * Every one is an ordinary identifier in C and in C++. Parameters are
 * test/argument_names_test's; functions and Base's type names are
 * test/name_screen_test's.
 *
 *   ccall, cglobal        Julia lets no module bind them, as an enumerator or
 *                         as a type
 *   Tuple, Union          a docstring on a method names them in the wrapper's
 *                         own module
 *   quote, macro, __      a type Julia's parser or lowering refuses
 *   _check_build_identity a function every wrapper defines for itself
 *   _pad_0, _pad_tail     fields the wrapper adds to a struct by itself
 *   baremodule            a field Julia's parser refuses
 *   x_                    declared as `x`, which a generated accessor calls
 *                         its own argument
 *   _anon1                the name the build makes up for a nameless member
 *   NTuple, Ptr           a type Julia has, as a member's type: the C++
 *                         wrapper read the member's `NTuple` as Base's
 *   Cint                  a record named like Julia's spelling of `int`, in
 *                         an array member: the thunk read it as `int`
 *   Float64, UInt32,      a record or an enum named like a Julia number type,
 *   Int16                 held by another record: the C wrapper measured the
 *                         member as Julia's type
 */
#ifndef IDENTIFIER_NAMES_H
#define IDENTIFIER_NAMES_H

#ifdef __cplusplus
#  define IN_NOEXCEPT noexcept
#else
#  define IN_NOEXCEPT
#endif

/* Enumerators. */
typedef enum { KIND_PLAIN = 0, ccall = 1, cglobal = 2, Union = 3 } Kind;
Kind kind_next(Kind k) IN_NOEXCEPT;

/* Enum types. `macro` is a bitmask, which is wrapped as an integer alias. */
enum quote { QUOTE_A = 0, QUOTE_B = 5, QUOTE_C = 6 };
typedef enum { MODE_READ = 1, MODE_WRITE = 2, MODE_EXEC = 4 } macro;
enum __ { UNDER_ZERO = 0, UNDER_SEVEN = 7, UNDER_NINE = 9 };
enum quote quote_after(enum quote q) IN_NOEXCEPT;
macro mode_or(macro a, macro b) IN_NOEXCEPT;
enum __ under_of(int n) IN_NOEXCEPT;

/* Records. */
struct Tuple { int a; int b; };
struct Tuple tuple_make(int a, int b) IN_NOEXCEPT;
int tuple_sum(struct Tuple t) IN_NOEXCEPT;

struct _check_build_identity { int v; };
int identity_v(const struct _check_build_identity *c) IN_NOEXCEPT;

struct cglobal { int n; };
int cglobal_n(struct cglobal g) IN_NOEXCEPT;

/* Members. A char, an int and a char: padding after the first and the last. */
struct padded { char _pad_0; int _pad_tail; char baremodule; };
struct padded padded_make(int a, int b, int c) IN_NOEXCEPT;
int padded_sum(struct padded p) IN_NOEXCEPT;

/* A union declared as `x`, and an enum declared as `c_quote`, as members of a
 * record with bitfields: its accessors spell both types. */
union x_ { int i; float f; };
struct holder { unsigned bits : 3; union x_ zero; enum quote q; };
struct holder holder_make(int bits, int i, enum quote q) IN_NOEXCEPT;
int holder_sum(const struct holder *h) IN_NOEXCEPT;
/* ...and of a record without bitfields, which is read through `getproperty`. */
struct keeps { int n; union x_ zero; };
struct keeps keeps_make(int n, int i) IN_NOEXCEPT;
int keeps_sum(const struct keeps *k) IN_NOEXCEPT;

/* A member of its own called `_anon1` beside a nameless one. */
struct anon { long _anon1[2]; struct { float a; unsigned short b : 8; }; };
struct anon anon_make(long first, float a, int b) IN_NOEXCEPT;

/* Types named like types Julia has, as the types of members. The functions
 * are not noexcept, so the C++ wrapper calls them through thunks. */
struct NTuple { signed char a; int b; };
enum Ptr { PTR_LOW = -2, PTR_ZERO = 0, PTR_HIGH = 9 };
struct boxes { struct NTuple one; enum Ptr p; struct NTuple two[2]; const struct NTuple *at; char tag; };
struct boxes boxes_make(int a, int b, enum Ptr p);
int boxes_sum(struct boxes x);

/* An array of a record named like Julia's `Cint`: 32 bytes, passed and
 * returned in memory. */
struct Cint { long long v; int w; };
struct pair_of { struct Cint two[2]; };
struct pair_of pair_make(long long a, long long b);
long long pair_sum(struct pair_of p);

/* Types named like the Julia types a wrapper spells C scalars with, each of
 * another size than Julia's: a record of 12 bytes, an untagged record of 6
 * and an enum of 4, held by value in another record. The wrapper's text never
 * says `Float64`, so nothing in it moved the record. The sizes are the same
 * on every host. */
struct Float64 { int a; int b; int c; };
typedef struct { short s[3]; } UInt32;
enum Int16 { I16_LOW = 1, I16_HIGH = 70000 };
struct twice { struct Float64 two[2]; };
struct scalars { struct Float64 two[2]; UInt32 u; short t; enum Int16 e; struct Float64 one; int tail; };
struct twice twice_make(int a);
int twice_sum(struct twice w);
struct scalars scalars_make(int a, int t);
int scalars_sum(struct scalars s);

#endif
