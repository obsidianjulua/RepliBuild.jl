/* Fixture of test_bitfield_members_live.jl: records with a bitfield, their
   `bool` bitfields and their members that are not bitfields. */
#ifndef BM_H
#define BM_H
#include <stdbool.h>
#include <stddef.h>

typedef bool flag_t;
struct flags { bool on : 1; unsigned level : 3; flag_t last : 1; int delta : 4; };
struct flags bm_flags(int v);          /* on = v, last = v */
int bm_on(struct flags f);
int bm_last(struct flags f);
int bm_level(struct flags f);
int bm_delta(struct flags f);

enum kind { K_NONE, K_LEAF, K_NODE };
struct pos { int row, col; };
union num { int i; double d; };
struct rec {
    unsigned short symbol;
    unsigned short ids[3];
    enum kind kind;
    struct pos at;
    double weight;
    const char *name;
    int *slots[2];
    union num n;
    struct flags inner;                /* a bitfield record held by value */
    char type;                         /* a Julia keyword as a member name */
    unsigned visible : 1, depth : 5;
};
struct rec bm_make(void);
int bm_symbol(struct rec r);
int bm_ids(struct rec r, int i);
int bm_kind(struct rec r);
int bm_at(struct rec r);               /* row * 100 + col */
double bm_weight(struct rec r);
const char *bm_name(struct rec r);
int bm_slot(struct rec r, int i);      /* *slots[i] */
double bm_num(struct rec r);
int bm_inner(struct rec r);            /* on + 10 * level */
int bm_type(struct rec r);
int bm_bits(struct rec r);             /* visible + 10 * depth */

/* A library function with the name an accessor would have. */
struct rec2 { int cells[2]; unsigned a : 3; };
int get_cells(struct rec2 r);
#endif
