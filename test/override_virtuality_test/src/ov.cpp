#include "ov.h"
using ov::Manual;
using ov::Hider;
ov::Executor::~Executor() = default;
Manual::Manual() = default;
int Manual::work() { ++runs; return stopped() ? -1 : 10 + runs; }
bool Manual::stopped() const { return flag; }
int Manual::scaled(int k) const { return stopped() ? 0 : 3 * k; }
void Manual::stop() { flag = true; }
Hider::Hider() = default;
int Hider::work() { return stopped() ? 0 : 2; }
bool Hider::stopped() const { return false; }
int Hider::scaled(long k) const { return static_cast<int>(k); }
int ov::run(ov::Executor *e) { return e->work() + e->scaled(2); }
