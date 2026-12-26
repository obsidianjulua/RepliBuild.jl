#include "owned.h"

namespace vo {

int live = 0;

Own make_own(int w) { if (w) return Owner(w); return -7; }
Num make_num(int w) { if (w) return 2.5; return -7; }
int own_n(Owner o) { return o.n; }
int live_owners() { return live; }

// 1000 times the alternative, and the value.
static int at(const Own& v) { return v.index() == 0 ? std::get<0>(v) : 1000 + std::get<1>(v).n; }
static double at(const Num& v) { return v.index() == 0 ? std::get<0>(v) : 1000 + std::get<1>(v); }
int    take_own(Own v) { return at(v); }
int    take_own_ref(const Own& v) { return at(v); }
double take_num(Num v) { return at(v); }
int    take_opt_own(std::optional<Own> v) { return v ? at(*v) : -1; }
double take_opt_num(std::optional<Num> v) { return v ? at(*v) : -1; }
int    take_pair_own(std::pair<int, Own> v) { return v.first; }
int    take_pair_num(std::pair<int, Num> v) { return v.first; }
int    take_pair_both(std::pair<Num, Owner> v) { return v.second.n; }
int    take_holds_own(HoldsOwn v) { return v.tag; }
int    take_holds_num(HoldsNum v) { return v.tag; }

}  // namespace vo
