/* The library's own source: hu/point.h only, never hu/api.h. */
#include "hu/point.h"

int hu_norm1(hu_point p) { return (p.x < 0 ? -p.x : p.x) + (p.y < 0 ? -p.y : p.y); }
