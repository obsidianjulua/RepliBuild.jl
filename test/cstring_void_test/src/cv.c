#include "cv.h"
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
static int count;
char *cv_text(int n) { char *p = (char *)malloc(n + 1); memset(p, 'x', n); p[n] = 0; return p; }
void cv_release(void *p) { free(p); ++count; }
int cv_released(void) { return count; }
int cv_first(const void *p) { return p ? *(const unsigned char *)p : -1; }
int cv_length(const char *s) { return (int)strlen(s); }
int cv_sum(const void *p, ...) { va_list a; va_start(a, p); int r = cv_first(p) + va_arg(a, int); va_end(a); return r; }
