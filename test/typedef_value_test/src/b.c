#include "values.h"

typedef double side_t;
typedef long long same_t;
typedef struct tock *either_ptr;
typedef int mixed_t;
enum top { LEVEL_TOP = 3 };

int call_it(my_callback f, int x) { return f(x); }
int call_fn(my_function *f, int x) { return f(x) + 1; }
int three_sum(my_three t) { return t[0] + t[1] + t[2]; }
my_nothing *nothing_same(my_nothing *p) { return p; }
Float64 f64(Float64 x) { return x + 1; }
int dict_in(Dict d) { return d + 1; }
double tock_get(const struct tock *t) { return t->d; }
double side_b(void *p) {
    side_t s = *(side_t *)p; same_t q = (same_t)s; either_ptr e = (either_ptr)p; mixed_t m = (mixed_t)s;
    return s + (double)q + e->d + m;
}
#ifdef __cplusplus
extern "C"
#endif
int taken(int x) { return x + 1; }
#ifdef __cplusplus
extern "C"
#endif
int top_get(enum top t) { return (int)t; }

int size_of(int which) {
    switch (which) {
    case 0: return (int)sizeof(my_thread_t);
    case 1: return (int)sizeof(my_file);
    case 2: return (int)sizeof(my_port);
    case 3: return (int)sizeof(my_len);
    case 4: return (int)sizeof(my_real);
    case 5: return (int)sizeof(my_small);
    case 6: return (int)sizeof(my_flag);
    case 7: return (int)sizeof(my_char);
    case 8: return (int)sizeof(tick_ptr);
    default: return -1;
    }
}
