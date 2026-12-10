#include "conflict_trap.h"

/* beta's types: another `impl`, `Mode` and `Kind` under the same bare names. */

double ct_vocab_score(beta::impl v)
{
    if (v.n_vocab < 0)
        throw 2;
    return v.scores * v.n_vocab;
}

beta::Kind ct_kind(int x)
{
    if (x < 0)
        throw 3;
    return x ? beta::Kind::K_Q : beta::Kind::K_P;
}

int ct_beta_mode(beta::Mode m)
{
    if (m == beta::MODE_R)
        throw 4;
    return static_cast<int>(m) + 7;
}

/* The other anonymous namespace's `ct_state`, `ct_level` and `ct_tone` (see alpha.cpp). */
namespace {
struct ct_state { double v; int n; };                      /* 16 B */
enum ct_level : int { LEVEL_OFF = 0, LEVEL_ON = 9 };       /* 4 B */
enum ct_tone { TONE_C = 0, TONE_D = 1, TONE_E = 2 };       /* 4 B */
}

/* C linkage; the two that may throw are thunks, but for the trap. */
extern "C" {
double ct_state_two(ct_state s) { return s.v * s.n; }

int ct_tone_twice(ct_tone t) { return static_cast<int>(t) * 2; }   /* beta's ct_tone, in the DWARF */

double ct_state_score(ct_state s)
{
    if (s.n < 0)
        throw 5;
    return s.v + s.n;
}

ct_level ct_level_b(int x)
{
    if (x < 0)
        throw 6;
    return x ? LEVEL_ON : LEVEL_OFF;
}
}
