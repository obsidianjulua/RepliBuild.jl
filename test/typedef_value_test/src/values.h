/* A header's own names for numbers and pointers: what the storage of an
 * out-parameter, a handle or an index is called. */
#ifndef VALUES_H
#define VALUES_H
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef pthread_t my_thread_t;        /* a system typedef's name, given by the library */
typedef int my_file;
typedef my_file my_other_file;        /* a typedef of a typedef */
typedef const int my_fixed;
typedef unsigned short my_port;
typedef uint32_t my_id;
typedef size_t my_len;
typedef double my_real;
typedef float my_small;
typedef bool my_flag;
typedef char my_char;                 /* the host's `char` */
typedef unsigned char my_byte;

struct tick { int a; double b; };
struct tock { double d; };
struct ghost;                         /* only declared */
typedef struct tick *tick_ptr;
typedef const struct tick *tick_view;
typedef struct ghost *my_handle;
typedef void *my_any;
typedef const char *my_text;
typedef my_file *my_files;
typedef enum { LEVEL_LOW, LEVEL_HIGH } level;
typedef level *level_ptr;

typedef int (*my_callback)(int);      /* none of these is a number or a pointer to data */
typedef int my_function(int);
typedef int my_three[3];
typedef void my_nothing;

typedef double Float64;               /* Julia's own name, for the same type */
typedef int Dict;                     /* Julia's own name, for something else */

int start(my_thread_t *t, my_file f);
my_thread_t next_thread(my_thread_t t);
my_file file_add(my_file f, my_other_file g, my_fixed h);
my_port port_next(my_port p);
my_id id_next(my_id i);
my_len len_next(my_len n);
my_real real_half(my_real r);
my_small small_half(my_small r);
my_flag flag_not(my_flag f);
my_char char_neg(my_char c);
my_byte byte_neg(my_byte b);
double tick_sum(tick_ptr t);
double tick_look(tick_view t);
int ghost_open(my_handle *out);
int ghost_id(my_handle g);
my_any any_same(my_any p);
int text_len(my_text s);
int files_sum(my_files f, my_len n);
int level_set(level_ptr l);
int call_it(my_callback f, int x);
int call_fn(my_function *f, int x);
int three_sum(my_three t);
my_nothing *nothing_same(my_nothing *p);
Float64 f64(Float64 x);
int dict_in(Dict d);
double tock_get(const struct tock *t);
int size_of(int which);
double side_a(void *p);
double side_b(void *p);

#ifdef __cplusplus
}
#endif
#endif
