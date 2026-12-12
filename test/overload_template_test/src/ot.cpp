// The library's own source: one exported function, and none of the header's
// inline functions used.
#include "ot/ot.hpp"

namespace ot {
__attribute__((visibility("default"))) int version() { return 7; }
}
