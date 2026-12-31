#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#define NX noexcept
#else
#define NX
#endif
typedef enum op { OP_NEG = -1, OP_NONE = 0, OP_ADD = 7, OP_SUB = 300 } op;

/* Integers documented as an `op`. */
typedef struct custom { unsigned int id; unsigned char small; long wide[2]; } custom;
/* Four bytes of padding. */
typedef struct rename_rec { unsigned int id; const char *name; } rename_rec;
/* Padding twice and at the end. */
typedef struct gaps { char tag; double v; short s; } gaps;
/* Members named like the padding a wrapper adds, and like things its text names. */
typedef struct names_rec { char _pad_0; int Base; char names_rec; double _pad_tail; } names_rec;
/* Text, full text with no NUL, rows of text, and bytes that are not text. */
typedef struct insn { int id; char mnemonic[8]; char full[4]; char rows[2][6]; signed char sc[4]; unsigned char raw[3]; } insn;
#ifndef __cplusplus
/* A function of the struct's name taking as many values as it has members. */
struct pair3 { char c; int n; };
int pair3(int c, int n);
int pair3_n(const struct pair3 *p);
#endif

unsigned long custom_sum(const custom *c) NX;
int rename_ok(const rename_rec *r) NX;
double gaps_sum(const gaps *g) NX;
double names_sum(const names_rec *n) NX;
void insn_fill(insn *i) NX;
int zero_gaps(const gaps *g) NX;
#ifdef __cplusplus
}
#endif
