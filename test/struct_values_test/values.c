#include "values.h"
#include <string.h>

unsigned long custom_sum(const custom *c) NX { return c->id * 1000000ul + c->small * 1000ul + (unsigned long)(c->wide[0] + c->wide[1]); }
int rename_ok(const rename_rec *r) NX { return r->name && !strcmp(r->name, "mov") ? (int)r->id : -1; }
double gaps_sum(const gaps *g) NX { return g->tag * 100.0 + g->v + g->s * 1000.0; }
double names_sum(const names_rec *n) NX { return n->_pad_0 + n->Base * 10.0 + n->names_rec * 100.0 + n->_pad_tail; }
void insn_fill(insn *i) NX {
    memset(i, 0xff, sizeof *i);
    i->id = 1;
    memcpy(i->mnemonic, "mov\0zz", 7);
    memcpy(i->full, "abcd", 4);
    strcpy(i->rows[0], "one"); strcpy(i->rows[1], "three");
    memcpy(i->sc, "h\xc3\xa9", 4);
    memcpy(i->raw, "\1\2\3", 3);
}
/* Whether every byte of padding is zero. */
int zero_gaps(const gaps *g) NX {
    const unsigned char *p = (const unsigned char *)g;
    size_t i;
    for (i = 1; i < offsetof(gaps, v); i++) if (p[i]) return 0;
    for (i = offsetof(gaps, s) + sizeof g->s; i < sizeof *g; i++) if (p[i]) return 0;
    return 1;
}
#ifndef __cplusplus
int pair3(int c, int n) { return c * n; }
int pair3_n(const struct pair3 *p) { return p->n; }
#endif
