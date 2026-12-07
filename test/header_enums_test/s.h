/* Two things a header says that the wrapper used to lose
 * (test_header_enums_live.jl):
 *   - a parameter typed by a bitmask enum took only that exact integer type,
 *     so `key_press(1, 0)` was a MethodError (libvterm's VTermModifier);
 *   - an anonymous enum's constants were bound nowhere (libvterm's
 *     VTERM_UNDERLINE_*), and a struct tag of one's name must keep its type. */
#ifndef HEADER_ENUMS_S_H
#define HEADER_ENUMS_S_H

#ifdef __cplusplus
#  define RB_NOEXCEPT noexcept
#else
#  define RB_NOEXCEPT
#endif

typedef enum {
    MOD_NONE  = 0x00,
    MOD_SHIFT = 0x01,
    MOD_ALT   = 0x02,
    MOD_CTRL  = 0x04,
    ALL_MODS  = 0x07
} Modifier;

/* key * 100 + mods */
int key_press(int key, Modifier mods) RB_NOEXCEPT;

enum {
    SHAPE_BLOCK = 1,
    SHAPE_UNDERLINE,
    SHAPE_BAR
};

enum {
    UL_OFF,
    UL_SINGLE,
    UL_DOUBLE,
    UL_CURLY
};

/* A struct tag and an anonymous enum's constant of one name: C keeps tags
 * apart, and the wrapper keeps the struct. */
struct tag { int x; };
enum { tag = 11, NOT_A_TAG = 12 };

/* The values as C has them, to compare with the wrapper's. */
int shape_bar(void) RB_NOEXCEPT;
int ul_curly(void) RB_NOEXCEPT;
int tag_x(const struct tag *t) RB_NOEXCEPT;

#endif
