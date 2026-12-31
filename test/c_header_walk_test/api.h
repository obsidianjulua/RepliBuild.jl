/* A C header that is not C++: `_Bool`, `restrict` and a member called `class`
 * (libvterm spells its bitfields `_Bool`). What only a header has, an enum no
 * function uses and the constants of an enum with no name, is read from here. */
#ifndef CHW_API_H
#define CHW_API_H

typedef struct {
    _Bool initial : 1;
    int class;
} Fragment;

enum { UL_OFF, UL_SINGLE, UL_CURLY = 9 };

enum Unused { UNUSED_LOW = -5, UNUSED_HIGH = 7 };

int fragment_class(const Fragment *restrict f);
int ul_curly(void);
int unused_low(void);

#endif
