#include "shapes.hpp"

namespace mr {

int Alpha::get() const noexcept { return v; }
int Alpha::scaled(int k) const { return v * k; }
Alpha Alpha::twice() const { return Alpha{2 * v}; }

int Beta::get() const noexcept { return 100 + v; }
int Beta::scaled(int k) const { return 100 + v * k; }
Beta Beta::twice() const { return Beta{2 * v}; }

int Gamma::extra() const { return v + w; }

int Delta::get() const noexcept { return 1000 + v; }

static int held_count = 0;
Held::Held(int v_) : v(v_) { ++held_count; }
Held::Held(const Held& o) : v(o.v) { ++held_count; }
Held::~Held() { --held_count; }
int Held::get() const noexcept { return 10000 + v; }
int Held::scaled(int k) const { return 10000 + v * k; }
Held make_held(int v) { return Held(v); }
int live_held() { return held_count; }

static Alpha alphas[2] = {{7}, {8}};
static Beta betas[2] = {{7}, {8}};
static Gamma gammas[2];
Alpha* alpha_at(int i) { return &alphas[i]; }
Beta* beta_at(int i) { return &betas[i]; }
Gamma* gamma_at(int i) {
    gammas[i].v = 5 + i;
    gammas[i].w = 9;
    return &gammas[i];
}

}  // namespace mr

Gadget::~Gadget() {}
int Gadget::get() const noexcept { return 20000 + v; }
Gadget* make_gadget(int v) {
    Gadget* g = new Gadget();
    g->v = v;
    return g;
}
