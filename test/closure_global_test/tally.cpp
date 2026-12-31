#include "tally.h"

template struct ty::Tally<ty::Twice>;

int ty::use(ty::Tally<ty::Twice> &t, int x) { return t.call(x); }
int ty::use_adder(ty::Tally<ty::Adder> &t, int x) { return t.call(x); }
int ty::use_both(ty::Both<ty::Twice> *b) { return b->right(); }
ty::Both<ty::Twice> *ty::make_both() { return new ty::Both<ty::Twice>(); }

int run_hidden(int x) { return ty::hidden(x) + ty::hidden_in(1) + ty::hidden_in('a'); }
