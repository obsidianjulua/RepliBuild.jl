/* Members whose names differ only in underscores: oneDNN's nGEN names its
 * padding `_` and `__`. */
#ifndef UM_H
#define UM_H
#include <stdint.h>
#ifdef __cplusplus
#define UM_API extern "C"
#else
#define UM_API
#endif

/* The report's shape: the encoding is one member of an unnamed union. */
struct imm32 { uint64_t _; uint32_t __; uint32_t imm; };
struct instr { union { struct { uint64_t _; uint32_t __; uint32_t imm; } imm32; uint32_t raw[4]; }; };

struct pads { int32_t _; int32_t __; int32_t ___; };
struct twin { int32_t a_b; double a__b; };
struct word { int32_t type; int32_t type_; int32_t end; int32_t end_; };
struct bits { uint32_t _ : 3; uint32_t __ : 5; uint32_t v; };
union  over { int32_t _; float __; };
/* No twin: its fields are named as they always were. */
struct lone { int32_t __; int32_t type; };

UM_API struct imm32 imm32_make(uint64_t a, uint32_t b, uint32_t c);
UM_API uint64_t imm32_get(const struct imm32 *p, int which);
UM_API uint64_t imm32_get_value(struct imm32 v, int which);
UM_API uint32_t instr_get(const struct instr *p, int which);
UM_API void instr_fill(struct instr *p);
UM_API int32_t pads_get(const struct pads *p, int which);
UM_API void twin_fill(struct twin *p);
UM_API double twin_get(const struct twin *p, int which);
UM_API int32_t word_get(const struct word *p, int which);
UM_API uint32_t bits_get(const struct bits *p, int which);
UM_API int32_t over_get(const union over *p);
UM_API int32_t lone_get(const struct lone *p, int which);
UM_API int um_offset(int which);

#ifdef __cplusplus
struct low { int32_t a_b; int32_t _; };
struct high : low { int32_t a__b; int32_t __; };
UM_API int32_t high_get(const high *p, int which);
#endif
#endif
