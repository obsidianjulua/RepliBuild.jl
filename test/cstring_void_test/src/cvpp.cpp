#include "cv.c"
#include <stdexcept>
int cv_thunked(const void *p) { if (!p) throw std::runtime_error("null"); return cv_first(p); }
