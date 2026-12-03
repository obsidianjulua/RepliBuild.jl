// The library's own source: one exported function, and none of the header's
// templates or inline functions used.
#include "inst/inst.hpp"

namespace inst {
__attribute__((visibility("default"))) int version() { return 3; }
}
