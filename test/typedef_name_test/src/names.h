/* Types under the names a C header gives them: the tag is private, the typedef
 * is what the documentation and every caller say. */
#ifndef NAMES_H
#define NAMES_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct tick_s tick_t;                 /* named before it is defined */
struct tick_s { long long a; double b; };
typedef tick_t clock_tick;                    /* a typedef of a typedef */
typedef const struct tick_s fixed_tick;

typedef union val_u { double d; long long i; } val_t;
typedef enum mode_e { MODE_OFF = 0, MODE_ON = 7 } mode_kind;
typedef struct { short x, y; } pair_t, couple_t;   /* no tag: the type has one of the names */
typedef struct ghost_s ghost_t;               /* only declared */

typedef struct tick_s *tick_ptr;              /* neither is a name of the struct itself */
typedef struct tick_s tick_one[1];

typedef struct dict_s { int n; } Dict;        /* Julia's own name */
struct Float64 { int hi, lo, tag; };          /* the wrapper renames this one */
typedef struct Float64 real_box;

struct left_s { int l; };
struct right_s { double r; double s; };
struct taken_s { int t; };

tick_t tick_make(int a, double b);
int tick_init(tick_t *t);
double tick_sum(clock_tick t);
double tick_peek(fixed_tick *t);
double tick_ptr_sum(tick_ptr t);
double tick_one_sum(tick_one t);
double val_get(const val_t *v);
mode_kind mode_next(mode_kind m);
couple_t couple_swap(couple_t c);
ghost_t *ghost_get(void);
int ghost_is(ghost_t *g);
int dict_n(const Dict *d);
int real_tag(const real_box *r);
int left_get(const struct left_s *p);
double right_get(const struct right_s *p);
int taken_get(const struct taken_s *p);
int size_of(int which);

#ifdef __cplusplus
}
#endif
#endif
