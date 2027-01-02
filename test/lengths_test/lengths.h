/* Functions that return a pointer and say how long what it points at is in
   another parameter ([wrap.lengths], test_lengths_live.jl). One file for C and C++. */
#ifndef LENGTHS_H
#define LENGTHS_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct { int32_t row; double at; } ln_mark;
typedef struct ln_store ln_store;              /* only declared */
typedef union { int32_t i; float f; } ln_either;
typedef uint32_t ln_size;

/* Malloc'd and not ended with a zero byte; NULL, and *vallen untouched, for no such key. */
char *ln_get(const char *key, size_t keylen, size_t *vallen, int *status);
void ln_release(void *p);
int ln_released(void);

const char *ln_kept(int which, ln_size *n);        /* the library's own, with a zero byte inside */
const char *ln_from(const char *text, int from, size_t *n);   /* a pointer into its argument */
unsigned char *ln_bytes(int *n);
void *ln_raw(long *n);
const ln_mark *ln_marks(int32_t *n);
const int *ln_ints(int n);                         /* the caller's count */
const char *ln_head(const char *text, unsigned n);
const char *const *ln_names(size_t *n);
int8_t *ln_signed(unsigned short *n);
const int *ln_negative(int *n);                    /* a pointer, and -1 */
const int *ln_unnamed(int, size_t *);
const void *ln_find(const void *bytes, size_t size, int byte, size_t *left);  /* memchr */

ln_store *ln_open(size_t *n);
ln_either *ln_eithers(size_t *n);
int ln_count(const char *s, size_t *n);
const char *ln_flag(const char *s, const size_t *n, double w);

#ifdef __cplusplus
}
#endif
#endif
