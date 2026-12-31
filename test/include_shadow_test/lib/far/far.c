/* From another folder: "features.h" is src/'s, and so is <own.h>, a name the
   system does not have. */
#include <stdlib.h>
#include "features.h"
#include <own.h>
#include <is/api.h>

int is_far(void) { return abs(-(kFeature_B * 10 + IS_OWN)); }
