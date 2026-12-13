#include "vb.hpp"
namespace vb {
Base::~Base() = default;
int Base::kind() const { return 1; }
Poly::Poly() : flag(1), n(7) {}
int Poly::kind() const { return 2; }
Poly* make_poly() { return new Poly(); }
int poly_n(const Poly* p) { return p->n; }
int poly_flag(const Poly* p) { return p->flag; }
int poly_kind(const Poly* p) { return p->kind(); }
void free_poly(Poly* p) { delete p; }

Bits::~Bits() = default;
Bits* make_bits() { Bits* b = new Bits(); b->k = 5; return b; }
void free_bits(Bits* b) { delete b; }
}
