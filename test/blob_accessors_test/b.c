#include "b.h"

static const struct pt PTS[2] = {{8, 9}, {10, 11}};
static struct pt PT = {12, 13};
static struct pt *TABLE[1] = {&PT};
static const enum color HUES[2] = {GREEN, BLUE};
static union word WORDS[1];

static int same(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }

void pal_fill(struct pal *p) { p->n = 3; p->c[0] = RED; p->c[1] = BLUE; p->c[2] = GREEN; }
struct pal pal_make(void) { struct pal p; pal_fill(&p); return p; }
int pal_sum(struct pal p) { return p.n * 1000 + (int)p.c[0] * 100 + (int)p.c[1] * 10 + (int)p.c[2]; }
void book_fill(struct book *b) { b->id = 7; pal_fill(&b->pages[0]); pal_fill(&b->pages[1]); b->pages[1].n = 4; }

void op_fill(struct op *o) { o->type = 5; o->regs[0] = BLUE; o->regs[1] = RED; o->at = PTS; o->name = "op"; }
int op_check(const struct op *o) { return o->type == 6 && o->regs[0] == GREEN && o->regs[1] == BLUE && o->at == 0 && same(o->name, "op"); }
void detail_fill(struct detail *d) { d->groups[0] = 1; d->groups[1] = 2; d->groups[2] = 3; d->writeback = 1; op_fill(&d->sh); }
/* What test/probe.jl writes: writeback 9, and an arm of the union. */
int detail_check(const struct detail *d) { return d->groups[2] == 3 && d->writeback == 9 && d->arm.n == 3 && d->arm.c[1] == BLUE; }

void line_fill(struct line *l) {
    l->tag = 9;
    l->p[0].x = 1; l->p[0].y = 2; l->p[1].x = 3; l->p[1].y = 4;
    l->k[0] = BLUE; l->k[1] = RED; l->one = GREEN;
    l->raw[0] = 5; l->raw[1] = 6; l->raw[2] = 7;
    l->type = 5; l->best = PTS; l->table = TABLE; l->name = "line"; l->any = &PT; l->hue = HUES; l->words = WORDS;
    { struct pal q = pal_make(); l->pals[0] = q; q.n = 4; l->pals[1] = q; }
}
/* line_fill's values with the ones probe.jl changes. */
int line_check(const struct line *l) {
    return l->tag == 9 && l->p[0].x == 21 && l->p[0].y == 22 && l->p[1].x == 23 && l->p[1].y == 24 &&
           l->k[0] == GREEN && l->k[1] == GREEN && l->one == BLUE && l->raw[0] == 5 && l->raw[2] == 7 &&
           l->type == 6 && l->best == PTS + 1 && l->table == TABLE && same(l->name, "line") && l->any == 0 &&
           l->hue == HUES && l->words == WORDS && l->pals[0].n == 4 && l->pals[1].n == 3 && l->pals[1].c[1] == BLUE;
}
void sheet_fill(struct sheet *s) { s->c = 1; line_fill(&s->l[0]); line_fill(&s->l[1]); line_fill(&s->last); s->l[1].type = 8; }
int sheet_check(const struct sheet *s) { return s->c == 1 && s->l[0].type == 8 && s->l[1].type == 5 && s->last.type == 8 && s->last.p[1].y == 4; }

void node_fill(struct node *n) {
    n->key.i = 1; n->links[0].x = 2; n->links[0].y = 3; n->links[1].x = 4; n->links[1].y = 5;
    n->count = 2; n->best = PTS; n->w[0].i = 6; n->w[1].i = 7;
}
int node_check(const struct node *n) { return n->key.i == 1 && n->links[0].x == 4 && n->links[1].y == 3 && n->count == 2 && n->w[0].i == 7 && n->w[1].i == 6; }
