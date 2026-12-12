/* A record aligned to 64 bytes, as xxHash's XXH3_state_s is
 * (test_over_aligned_records_live.jl). No storage Julia makes is aligned past
 * 16; the wrapper gives `Ref(x)` storage at 64 and refuses any address of a
 * State that is not a multiple of 64 before the library runs. */
#ifndef OVER_ALIGNED_S_H
#define OVER_ALIGNED_S_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#  define RB_NOEXCEPT noexcept
#  define RB_ALIGNAS(n) alignas(n)
#else
#  define RB_NOEXCEPT
#  define RB_ALIGNAS(n) _Alignas(n)
#endif

typedef struct State {
    RB_ALIGNAS(64) uint64_t acc[8];
    uint64_t total;
    uint32_t calls;
} State;

/* The library's own record holding one: 64-aligned through it. */
typedef struct Holder {
    int tag;
    State s;
} Holder;

/* The library's allocator: 64-aligned. */
State *state_new(void) RB_NOEXCEPT;
void state_free(State *s) RB_NOEXCEPT;

/* Sets `s` from `seed` and returns how far `s` is past a multiple of 64 (0
 * when C's alignment is met). It never faults; every call given an address
 * that is not a multiple of 64 is counted (`state_misplaced`). */
int state_reset(State *s, uint64_t seed) RB_NOEXCEPT;
uint64_t state_total(const State *s) RB_NOEXCEPT;
unsigned state_misplaced(void) RB_NOEXCEPT;

/* `state_reset` on the State a Holder holds. */
int holder_reset(Holder *h, uint64_t seed) RB_NOEXCEPT;

/* By value: returned through a buffer the caller aligns. */
State state_make(uint64_t seed) RB_NOEXCEPT;

/* Not noexcept: in the C++ build it is called through a thunk. */
int state_touch(State *s, uint64_t seed);

/* Clears `s` with stores that assume C's alignment: on x86-64 an address that
 * is not a multiple of 16 faults here, which is what the Hub's xxhash did. */
void state_clear(State *s) RB_NOEXCEPT;

#endif
