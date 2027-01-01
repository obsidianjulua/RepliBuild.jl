#include "values.h"
#include <string.h>

typedef int side_t;                   /* a double in b.c */
typedef long same_t;                  /* a long long in b.c: one type to Julia here */
typedef struct tick *either_ptr;      /* a pointer to another struct in b.c */
typedef struct tick mixed_t;          /* a number in b.c */
typedef int taken;                    /* a function in b.c */
typedef int LEVEL_TOP;                /* an enumerator in b.c */

static int ghost_storage;

int start(my_thread_t *t, my_file f) { *t = 7ul + (unsigned long)f; return 0; }
my_thread_t next_thread(my_thread_t t) { return t + 1; }
my_file file_add(my_file f, my_other_file g, my_fixed h) { return f + g + h; }
my_port port_next(my_port p) { return (my_port)(p + 1); }
my_id id_next(my_id i) { return i + 1; }
my_len len_next(my_len n) { return n + 1; }
my_real real_half(my_real r) { return r / 2; }
my_small small_half(my_small r) { return r / 2; }
my_flag flag_not(my_flag f) { return !f; }
my_char char_neg(my_char c) { return (my_char)-c; }
my_byte byte_neg(my_byte b) { return (my_byte)-b; }
double tick_sum(tick_ptr t) { return t->a + t->b; }
double tick_look(tick_view t) { return t->a * 100 + t->b; }
int ghost_open(my_handle *out) { *out = (my_handle)(void *)&ghost_storage; return 0; }
int ghost_id(my_handle g) { return (void *)g == (void *)&ghost_storage; }
my_any any_same(my_any p) { return p; }
int text_len(my_text s) { return (int)strlen(s); }
int files_sum(my_files f, my_len n) { int s = 0; for (my_len i = 0; i < n; i++) s += f[i]; return s; }
int level_set(level_ptr l) { *l = LEVEL_HIGH; return 0; }
double side_a(void *p) {
    side_t s = *(side_t *)p; same_t q = s; either_ptr e = (either_ptr)p; mixed_t *m = (mixed_t *)p; taken t = s;
    return (double)s + (double)q + (double)e->a + (double)m->a + (double)t;
}
#ifdef __cplusplus
extern "C"
#endif
int top_in(LEVEL_TOP t) { return t + 1; }
