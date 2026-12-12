#include "user.h"
#include "ver.h"
#include "world.h"

/* world_answer() + the counter after one bump through ver */
int user_sum(void) { return world_answer() + ver_bump(); }
