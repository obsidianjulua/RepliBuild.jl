/* test_header_enums_live.jl */
#include "s.h"

int key_press(int key, Modifier mods) RB_NOEXCEPT { return key * 100 + (int)mods; }
int shape_bar(void) RB_NOEXCEPT { return SHAPE_BAR; }
int ul_curly(void) RB_NOEXCEPT { return UL_CURLY; }
int tag_x(const struct tag *t) RB_NOEXCEPT { return t->x; }
