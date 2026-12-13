#include "vr.h"

namespace vx {
double first(const v2d &a) { return a[0]; }
float lane(const v4f *a, int i) { return (*a)[i]; }

// Explicit instantiations: the library defines and exports each.
template v2d splat<v2d>(double);
template v2d twice<v2d>(const v2d &);
template v2d *at<v2d>(v2d *, int);
template v4f *at<v4f>(v4f *, int);
template v2d &pick<v2d>(v2d &, v2d &, int);
}
