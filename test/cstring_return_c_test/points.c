/* test_cstring_return_live.jl: functions that return a pointer into an
   argument, as strchr, strstr and a parser's "skip the blanks" do. The Julia
   wrapper copies the characters, and the argument has to be alive until it
   has. */
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

typedef struct cr_record { int id; char name[60]; } cr_record;

const char *cr_skip(const char *s) { while (*s == ' ') s++; return s; }
const char *cr_find(const char *s, int c) { return strchr(s, c); }
const char *cr_second(const char *a, const char *b) { (void)a; return b; }

/* strcpy's shape: the buffer it wrote is what it returns. */
char *cr_put(char *dst, const char *src) { return strcpy(dst, src); }

/* The fixed text, or with n > 0 the string in the variadic tail. */
const char *cr_pickf(int n, const char *fmt, ...) {
    va_list ap;
    const char *s = fmt;
    if (n > 0) { va_start(ap, fmt); s = va_arg(ap, const char *); va_end(ap); }
    return s;
}

/* The caller's to free ([wrap.cstring_owned]). */
char *cr_dup(const char *s) { return strdup(s); }
void cr_release(char *s) { free(s); }

/* No string argument. */
const char *cr_version(void) { return "1.0"; }
const char *cr_name(const cr_record *r) { return r->name; }
