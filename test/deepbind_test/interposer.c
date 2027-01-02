// An allocator in front of the C library's, as jemalloc is with LD_PRELOAD. Each
// block starts 16 bytes into one of the C library's and has a mark before it, so
// the C library's own `free` refuses it: a library that gets its memory here and
// frees it there ends the process, as it does with a real one. Memory without the
// mark (allocated before this was in front, or by a library that does not see
// it) is the C library's to free.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern void *__libc_malloc(size_t);
extern void *__libc_realloc(void *, size_t);
extern void __libc_free(void *);
extern void *__libc_memalign(size_t, size_t);

#define MARK 0x6b72616d21736968ull
typedef struct { uint64_t mark; uint32_t offset; uint32_t pad; } head;     // the 16 bytes before a block
static atomic_long calls;
long ip_calls(void) { return calls; }

static head *ours(void *p) {
    head *h = (head *) p - 1;
    return p && h->mark == MARK ? h : NULL;
}
static void *place(char *raw, size_t offset) {
    if (!raw) return NULL;
    head *h = (head *) (raw + offset) - 1;
    h->mark = MARK;
    h->offset = (uint32_t) offset;
    return raw + offset;
}
void *malloc(size_t n) {
    calls++;
    if (n > PTRDIFF_MAX - 16) { errno = ENOMEM; return NULL; }
    return place(__libc_malloc(n + 16), 16);
}
void free(void *p) {
    head *h = ours(p);
    if (!h) { __libc_free(p); return; }
    h->mark = 0;
    __libc_free((char *) p - h->offset);
}
void *calloc(size_t n, size_t size) {
    size_t all;
    if (__builtin_mul_overflow(n, size, &all)) { errno = ENOMEM; return NULL; }
    void *p = malloc(all);
    return p ? memset(p, 0, all) : NULL;
}
size_t malloc_usable_size(void *p) {
    static size_t (*theirs)(void *);
    if (!p) return 0;
    if (!theirs) theirs = (size_t (*)(void *)) dlsym(RTLD_NEXT, "malloc_usable_size");
    head *h = ours(p);
    return h ? theirs((char *) p - h->offset) - h->offset : theirs(p);
}
void *realloc(void *p, size_t n) {
    if (!p) return malloc(n);
    if (!n) { free(p); return NULL; }
    if (!ours(p)) return __libc_realloc(p, n);
    void *q = malloc(n);
    if (!q) return NULL;
    size_t had = malloc_usable_size(p);
    memcpy(q, p, had < n ? had : n);
    free(p);
    return q;
}
void *memalign(size_t align, size_t n) {
    calls++;
    if (align < 16) align = 16;
    return place(__libc_memalign(align, n + align), align);
}
void *aligned_alloc(size_t align, size_t n) { return memalign(align, n); }
int posix_memalign(void **out, size_t align, size_t n) {
    void *p = memalign(align, n);
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}
void *valloc(size_t n) { return memalign(4096, n); }
void *pvalloc(size_t n) { return memalign(4096, (n + 4095) & ~(size_t) 4095); }
