#include "plug.h"

static int counter = 0;

int plug_bump(void) { return ++counter; }
int plug_count(void) { return counter; }
