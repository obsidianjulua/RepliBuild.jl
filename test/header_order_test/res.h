// Includes err.h, so by itself it does not compile either; after exec.h it does.
#pragma once
#include "err.h"
namespace ho {
class HO_API Res { int v_; public: Res(int v) : v_(v) {} ~Res(); int get() const; int twice() const { return 2 * v_; } };
}
