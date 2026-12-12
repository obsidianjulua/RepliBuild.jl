#include "ptrref.h"

namespace pr {

int read_ref(Top *const &p) { return p->v; }
void set_out(Top *&out, Top *to) { out = to; }
int read_cref(const Top *const &p) { return p->v + 1; }

int read_ref_nx(Top *const &p) noexcept { return p->v + 2; }
void set_out_nx(Top *&out, Top *to) noexcept { out = to; }

int pick(Top *p) { return p->v + 1000; }
int pick(Top *const &p) { return p->v + 2000; }

int read_scoped(const A::V *const &p) { return p->v; }
double read_b(const B::V *p) { return p->w; }

int pair_sum(const Pair<const A::V *, const A::V *> &p) { return p.first->v + p.second->v; }

} // namespace pr
