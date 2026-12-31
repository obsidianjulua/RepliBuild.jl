/* Names that differ only in underscores, of every kind a wrapper binds. The
   same file is compiled as C and as C++ (test/test_type_underscores_live.jl). */
#ifndef TWINS_H
#define TWINS_H
#ifdef __cplusplus
extern "C" {
#endif

/* C's habit for the internal twin of a public name; the twin is the larger. */
struct pt_s { double d; };
struct pt__s { int i, j, k; };

/* No name is spelled `tie_a`. */
struct tie__a { int i; };
struct tie_a_ { double d; };

union un_v { int i; double d; };
union un__v { short s; };

/* One is only declared here: a handle. */
struct op_q { double d; };
struct op__q;

enum md_e { MD_LOW = 1, MD_TOP = 9 };
enum md__e { MD_IN = 100, MD_OUT = 300 };

/* Two enums, and one with both. */
enum ev { EV_READ = 3, EV_STOP = 8 };
enum ev_in { EV__READ = 100, EV_HALT = 230 };
enum one { ONE_X = 1, ONE__X = 5 };

/* Members alike in name and place, not in type. */
struct in_s { struct { int a; } v; };
struct in__s { struct { float a; } v; };

/* No twin: the names a wrapper always gave them. */
struct lone__s { int v; };
typedef struct node_ { int v; } node;
enum solo__e { SOLO__A = 4, SOLO_B_ = 7 };

struct hold { struct pt_s a; struct pt__s b[2]; struct op__q *h; enum md__e m; };

struct pt_s pt_make(double d);
double pt_get(struct pt_s p);
struct pt__s pt_make_in(int i, int j, int k);
int pt_get_in(struct pt__s p);
int tie_get(struct tie__a a, struct tie_a_ b);
int un_get(const union un_v *a, const union un__v *b);
struct op__q *op_open(int k);
int op_kind(struct op__q *h);
double op_value(const struct op_q *p);
int md_get(enum md_e a, enum md__e b);
enum md__e md_out(void);
int ev_get(enum ev a, enum ev_in b, enum one c);
int in_get(const struct in_s *p);
float in_get_in(const struct in__s *p);
int lone_get(struct lone__s l, node n, enum solo__e e);
struct hold hold_make(void);
int hold_get(const struct hold *h);
/* sizeof, and the last member's offset, as this compiler has them. */
int size_of(int which);
int last_offset(int which);

#ifdef __cplusplus
}
#endif
#endif
