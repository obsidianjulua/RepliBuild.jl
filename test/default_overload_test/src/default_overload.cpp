#include "default_overload.h"

namespace dov {

unsigned short h_value(const H *h) { return h->v; }
int box_kind(const Box *b) { return b->kind; }

/* Each constructor leaves a base that says which one ran: 100s for (int,
   int), the base itself for (int, double), 500s for float, 1000s for
   (Kind, int). */
Calc::Calc(int base, int extra) : m_base(100 + base + extra), m_scale(-1) {}
Calc::Calc(int base, double scale) : m_base(base), m_scale(scale) {}
Calc::Calc(float f) : m_base(500 + static_cast<int>(f)), m_scale(0) {}
Calc::Calc(Kind k, int n) : m_base(1000 + 10 * k + n), m_scale(0) {}
Calc::~Calc() {}

int Calc::tag(Kind k, int n) { return 1000 + 10 * k + n; }
int Calc::tag(float f) { return 500 + static_cast<int>(f); }
int Calc::add(int a, int b) { return 100 * a + b; }
int Calc::add(double d) { return -static_cast<int>(d); }

int Calc::vtag(Kind k, int n) { return 1000 + 10 * k + n; }
int Calc::vtag(float f) { return 500 + static_cast<int>(f); }
int Calc::vadd(int a, int b) { return 100 * a + b; }

int Calc::stag(Kind k, int n) { return 1000 + 10 * k + n; }
int Calc::stag(float f) { return 500 + static_cast<int>(f); }
int Calc::sadd(int a, int b) { return 100 * a + b; }

int Calc::refd(const Big &b, int k) const { return 100 * b.a + k; }
int Calc::rref(Big &&b, int k) { return 100 * b.a + k; }
int Calc::byval(Big b, int k) { return 100 * b.a + k; }

int Calc::sh(int a, int b) { return 100 * a + b; }
int Calc::sh(int a, double c) { return 100 * a + static_cast<int>(c * 10); }

int Calc::base() const { return m_base; }
double Calc::scale() const { return m_scale; }

}
