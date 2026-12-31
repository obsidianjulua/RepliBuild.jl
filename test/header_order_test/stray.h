// Compiles nowhere but in lib.cpp, which defines HO_STRAY for it.
#pragma once
namespace ho {
class HO_API Stray { HO_STRAY v_; public: Stray(int v) : v_(v) {} ~Stray(); int get() const; };
}
