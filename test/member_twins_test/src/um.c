#include "um.h"
#include <stddef.h>

struct imm32 imm32_make(uint64_t a, uint32_t b, uint32_t c) {
    struct imm32 r; r._ = a; r.__ = b; r.imm = c; return r;
}
uint64_t imm32_get(const struct imm32 *p, int which) {
    return which == 0 ? p->_ : which == 1 ? p->__ : p->imm;
}
uint64_t imm32_get_value(struct imm32 v, int which) { return imm32_get(&v, which); }
uint32_t instr_get(const struct instr *p, int which) {
    return which == 0 ? (uint32_t)p->imm32._ : which == 1 ? p->imm32.__ : p->imm32.imm;
}
void instr_fill(struct instr *p) { p->imm32._ = 11; p->imm32.__ = 22; p->imm32.imm = 33; }
int32_t pads_get(const struct pads *p, int which) {
    return which == 0 ? p->_ : which == 1 ? p->__ : p->___;
}
void twin_fill(struct twin *p) { p->a_b = 7; p->a__b = 2.5; }
double twin_get(const struct twin *p, int which) { return which == 0 ? p->a_b : p->a__b; }
int32_t word_get(const struct word *p, int which) {
    return which == 0 ? p->type : which == 1 ? p->type_ : which == 2 ? p->end : p->end_;
}
uint32_t bits_get(const struct bits *p, int which) {
    return which == 0 ? p->_ : which == 1 ? p->__ : p->v;
}
int32_t over_get(const union over *p) { return p->_; }
int32_t lone_get(const struct lone *p, int which) { return which == 0 ? p->__ : p->type; }
int um_offset(int which) {
    switch (which) {
    case 0: return (int)offsetof(struct imm32, _);
    case 1: return (int)offsetof(struct imm32, __);
    case 2: return (int)offsetof(struct pads, __);
    case 3: return (int)offsetof(struct pads, ___);
    case 4: return (int)offsetof(struct twin, a__b);
    case 5: return (int)offsetof(struct word, type);
    case 6: return (int)offsetof(struct word, type_);
    case 7: return (int)offsetof(struct word, end);
    case 8: return (int)offsetof(struct word, end_);
    }
    return -1;
}
#ifdef __cplusplus
int32_t high_get(const high *p, int which) {
    return which == 0 ? p->a_b : which == 1 ? p->_ : which == 2 ? p->a__b : p->__;
}
#endif
