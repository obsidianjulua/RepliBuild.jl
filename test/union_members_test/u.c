#include "u.h"
#include <stddef.h>
#include <string.h>

static int nums[2] = { 41, 42 };

void val_put_k(union val *u) { u->k = S_BLUE; }
void val_put_v(union val *u) { u->v[0] = 1.5f; u->v[1] = 2.5f; }
void val_put_text(union val *u) { memcpy(u->text, "hello", 6); }
void val_put_two(union val *u) { u->two[0].x = 1; u->two[0].y = 2; u->two[1].x = 3; u->two[1].y = 4; }
void val_put_ks(union val *u) { u->ks[0] = S_RED; u->ks[1] = S_NONE; u->ks[2] = S_BLUE; }
void val_put_ns(union val *u) { u->ns[0].i = 7; u->ns[1].f = 0.5f; }
void val_put_grid(union val *u) { for (int r = 0; r < 2; r++) for (int c = 0; c < 3; c++) u->grid[r][c] = (short)(10 * r + c); }
void val_put_ptrs(union val *u) { u->qs[0] = &nums[0]; u->qs[1] = &nums[1]; }
union val val_make(double d) { union val u; memset(&u, 0, sizeof u); u.d = d; return u; }

int val_check(const union val *u, int which) {
    switch (which) {
    case 0: return u->i == -5;
    case 1: return u->b == 200;
    case 2: return u->d == 5.0;
    case 3: return u->k == S_BLUE;
    case 4: return u->p.x == 8 && u->p.y == 9;
    case 5: return u->v[0] == 1.0f && u->v[1] == 0.25f;
    case 6: return u->two[0].x == 1 && u->two[1].y == 4;
    case 7: return u->ks[0] == S_BLUE && u->ks[1] == S_RED && u->ks[2] == S_NONE;
    case 8: return u->n.f == 0.5f;
    case 9: return u->ns[0].f == 0.5f && u->ns[1].i == 6;
    case 10: return u->grid[0][2] == 3 && u->grid[1][0] == -4;
    case 11: return u->q == &nums[1];
    }
    return 0;
}

long long op_read(const struct op *o, int which) {
    switch (which) {
    case 0: return o->reg;
    case 1: return o->imm;
    case 2: return o->at.y;
    case 3: return (long long)(4 * o->g);
    case 4: return (long long)(4 * o->data[2]);
    case 5: return o->type * 100 + o->size;
    }
    return -999;
}
struct op op_make(int type) { struct op o; memset(&o, 0, sizeof o); o.type = type; o.r = 0.5f; o.g = 1.5f; o.b = 2.5f; o.size = 12; return o; }
long long tight_read(const struct tight *t, int which) {
    switch (which) {
    case 0: return t->reg;
    case 1: return t->imm;
    case 2: return (long long)(4 * t->g);
    case 3: return t->tag * 100 + t->tail;
    }
    return -999;
}
int off_op(int which) {
    switch (which) {
    case 0: return (int)offsetof(struct op, imm);
    case 1: return (int)offsetof(struct op, b);
    case 2: return (int)offsetof(struct op, data);
    }
    return -1;
}
int off_tight(int which) { return which == 0 ? (int)offsetof(struct tight, imm) : (int)offsetof(struct tight, g); }
