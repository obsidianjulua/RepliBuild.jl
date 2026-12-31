#define CHW_CONFIGURED 1
#include "api.h"
#include "needs_config.h"

int fragment_class(const Fragment *restrict f) { return f->initial ? f->class : -1; }
int ul_curly(void) { return UL_CURLY; }
/* The number, not the name: naming it would put the enum in the debug info. */
int unused_low(void) { return -5; }
