#include "ver.h"

static int count = 0;

int ver_bump(void) { return ++count; }
int ver_count(void) { return count; }
