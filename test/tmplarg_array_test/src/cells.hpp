#pragma once
#include <cstdint>

// Class templates with an enumerator or a `short` among their arguments, which
// the compiler and the DWARF spell as a cast: `Cell<2, (Tag)1>`,
// `Cell<2, (Tag)-1>`, `ShortCell<2, (short)-3>`; and the same class with an
// `int` there (`Same<2, 1>`), the control. Every record below holds an ARRAY
// of one of them.
enum Tag { minus = -1, plain = 0, other = 1 };
template <int N, Tag T> struct Cell { float v[N]; };
template <int N, short S> struct ShortCell { float v[N]; };
template <int N, int T> struct Same { float v[N]; };

// 16 bytes: two SSE registers.
struct SmallEnum { Cell<2, other> c[2]; };
struct SmallNeg { Cell<2, minus> c[2]; };
struct SmallShort { ShortCell<2, -3> c[2]; };
struct SmallGrid { Cell<1, other> c[2][2]; };
struct SmallSame { Same<2, 1> c[2]; };
// 16 bytes, one general and one SSE register.
template <Tag T> struct Word { int i; };
struct MixedEnum { Word<other> w[2]; double d; };

// 48 bytes, aligned to 4: memory, in an 8-aligned slot.
struct MidEnum { Cell<4, other> c[3]; };
struct MidSame { Same<4, 1> c[3]; };

// Aligned to 16 by a SIMD member, with no `alignas` anywhere, so the DWARF
// states no alignment and only the element's layout tells.
typedef float lanes __attribute__((vector_size(16)));
template <int N, Tag T> struct Vec { union { float v[N]; lanes data[N / 4]; }; };
template <int N, short S> struct ShortVec { union { float v[N]; lanes data[N / 4]; }; };
template <int N, int T> struct SameVec { union { float v[N]; lanes data[N / 4]; }; };
struct BigEnum { Vec<4, other> c[2]; };            // 32 bytes
struct BigNeg { Vec<4, minus> c[2]; };
struct BigShort { ShortVec<4, -3> c[2]; };
struct BigSame { SameVec<4, 1> c[2]; };
struct HugeEnum { Vec<8, other> c[4]; };           // 128 bytes
struct HugeSame { SameVec<8, 1> c[4]; };

// A function pointer inside the template arguments is not the member's own
// declarator, and an array of function pointers is an array.
typedef int (*Step)(int);
template <class F> struct Slot { F f; double w; };
struct HoldsSlot { Slot<int (*)(int)> s; };        // INTEGER, SSE
struct TwoSteps { int (*f[2])(int); };             // INTEGER, INTEGER

#define TA_CROSS(R)                                                                          \
    float ta_sum_##R(R s);                                                                   \
    /* seven integers: the seventh is on the stack, so a 16-aligned record after it          \
       starts at 16 and not at 8 */                                                          \
    float ta_odd_##R(long a, long b, long c, long d, long e, long f, long g, R s);           \
    /* eight: the record starts at 16 whatever its alignment */                              \
    float ta_even_##R(long a, long b, long c, long d, long e, long f, long g, long h, R s);  \
    R ta_make_##R(float x);

TA_CROSS(SmallEnum) TA_CROSS(SmallNeg) TA_CROSS(SmallShort) TA_CROSS(SmallGrid) TA_CROSS(SmallSame)
TA_CROSS(MidEnum) TA_CROSS(MidSame)
TA_CROSS(BigEnum) TA_CROSS(BigNeg) TA_CROSS(BigShort) TA_CROSS(BigSame)
TA_CROSS(HugeEnum) TA_CROSS(HugeSame)

// Where the caller put the object the last `ta_make_` returned, modulo 16.
int ta_last_misalignment();

double ta_mixed_sum(MixedEnum m);                  // w0 + 10*w1 + 100*d
MixedEnum ta_mixed_make(int a, int b, double d);

double ta_slot_run(HoldsSlot h, int x);            // f(x) * w
HoldsSlot ta_slot_make(double w);                  // f adds one
int ta_steps_run(TwoSteps t, int x);               // f0(x) * 100 + f1(x)
TwoSteps ta_steps_make();                          // adds one, doubles
