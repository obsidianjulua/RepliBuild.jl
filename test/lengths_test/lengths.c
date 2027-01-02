#include "lengths.h"
#include <stdlib.h>
#include <string.h>

static int released;
static const char stored[] = "a\0bcTRAILING";
static const ln_mark marks[] = {{1, 0.5}, {2, 1.5}, {3, 2.5}};
static const int ints[] = {10, 20, 30, 40};
static const char *const names[] = {"ada", "bob"};

char *ln_get(const char *key, size_t keylen, size_t *vallen, int *status) {
    *status = 7;
    if (keylen == 0) return NULL;
    char *out = malloc(keylen * 2 + 8);
    memcpy(out, key, keylen);
    memcpy(out + keylen, key, keylen);
    memcpy(out + keylen * 2, "GARBAGE", 8);       /* what a read to the next zero byte would add */
    *vallen = keylen * 2;
    return out;
}
void ln_release(void *p) { released++; free(p); }
int ln_released(void) { return released; }

const char *ln_kept(int which, ln_size *n) { *n = which == 0 ? 4 : 0; return which < 0 ? NULL : stored; }
const char *ln_from(const char *text, int from, size_t *n) { *n = strlen(text + from) - 1; return text + from; }
unsigned char *ln_bytes(int *n) { static unsigned char b[] = {1, 0, 255, 9}; *n = 3; return b; }
void *ln_raw(long *n) { static unsigned char b[] = {7, 0, 8, 9}; *n = 3; return b; }
const ln_mark *ln_marks(int32_t *n) { *n = 3; return marks; }
const int *ln_ints(int n) { return n > 4 ? NULL : ints; }
const char *ln_head(const char *text, unsigned n) { (void)n; return text; }
const char *const *ln_names(size_t *n) { *n = 2; return names; }
int8_t *ln_signed(unsigned short *n) { static int8_t b[] = {-1, 2}; *n = 2; return b; }
const int *ln_negative(int *n) { *n = -1; return ints; }
const int *ln_unnamed(int from, size_t *n) { *n = 4 - from; return ints + from; }
const void *ln_find(const void *bytes, size_t size, int byte, size_t *left) {
    const char *p = memchr(bytes, byte, size);
    *left = p ? size - (size_t)(p - (const char *)bytes) : 0;
    return p;
}

struct ln_store { int x; };
ln_store *ln_open(size_t *n) { static ln_store s; *n = 1; return &s; }
ln_either *ln_eithers(size_t *n) { static ln_either e; *n = 1; return &e; }
int ln_count(const char *s, size_t *n) { *n = strlen(s); return 0; }
const char *ln_flag(const char *s, const size_t *n, double w) { (void)n; (void)w; return s; }
