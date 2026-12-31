#pragma once
#include "api.h"
namespace ho {
class HO_API Exec { int n_; public: Exec(int n) : n_(n) {} Exec(const Exec& o); ~Exec(); int width() const; };
}
