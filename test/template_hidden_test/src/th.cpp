#include "th/th.hpp"

// The library's one function of its own, exported as a library built with
// -fvisibility=hidden exports its API. It uses Acc<double> only as a type: it
// calls no member of it.
__attribute__((visibility("default"))) double th_read(const th::Acc<double>* a) { return a->v; }
