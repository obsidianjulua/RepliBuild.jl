/* Members named with words Julia keeps for itself
 * (test_member_offset_names_live.jl). Both wrappers name those fields
 * `type_`, `end_` and `function_`; `member_offset` takes the field's name
 * and the C spelling alike. A union is read at the C spelling, and keeps it. */
#ifndef MEMBER_NAMES_S_H
#define MEMBER_NAMES_S_H

#ifdef __cplusplus
#  define RB_NOEXCEPT noexcept
#else
#  define RB_NOEXCEPT
#endif

struct S { int type; double end; char function; int plain; };
union U { int type; float f; };

/* A pointer to a static S {7, 2.5, 'x', 9}. */
const struct S *s_get(void) RB_NOEXCEPT;
int s_sum(const struct S *s, const union U *u) RB_NOEXCEPT;

#endif
