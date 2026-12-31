/* Callbacks a library takes as parameters and keeps in records. */
#ifndef CB_H
#define CB_H
#include <sys/socket.h>
#ifdef __cplusplus
extern "C" {
#endif

struct item { int id; double weight; };
struct pos { unsigned row, col; };
enum mode { MODE_OFF, MODE_ON = 5 };

typedef void (*tick_fn)(void);                       /* `(void)` in a header */
typedef int (*byte_fn)(unsigned char, void *);       /* no parameter names */

typedef int (*addr_cb)(const struct sockaddr *a, int n); /* a system struct */

int run_tick(tick_fn tick);
int run_addr(addr_cb cb);
int run_byte(byte_fn byte, void *user);
int run_visit(void (*visit)(struct item *it, int at), int n);
int run_nested(int (*outer)(int (*inner)(int), int), int x);
int run_mode(enum mode (*pick)(enum mode, const char *));
unsigned run_pos(struct pos (*step)(struct pos at, unsigned by));
int run_logger(int (*logger)(const char *, ...));

/* By value in memory, where Julia would look in registers. */
#pragma pack(push, 1)
struct tight { char tag; int v[2]; };
#pragma pack(pop)
int run_tight(int (*take)(struct tight));
int run_tight_back(struct tight (*give)(int));

/* Fields. */
struct input {
    void *user;
    const char *(*read)(void *user, unsigned at, struct pos p, unsigned *got);
    tick_fn done;
    int (*note)(const char *, ...);
};
int feed(struct input in);
struct handlers { int (*table[2])(int); };
int run_table(const struct handlers *h);

/* Held as bytes: a named union is a member. */
union key { int i; void *p; };
struct held { union key key; int (*cmp)(const struct item *, const struct item *); };
int run_held(const struct held *h);

/* A union, and a record with bitfields. */
union slot { int (*call)(int); long raw; };
int run_slot(const union slot *s);
struct flagged { unsigned on : 1; unsigned level : 5; int (*level_of)(unsigned); };
int run_flagged(const struct flagged *f);

/* No callback: no docstring. */
struct plain { int a; };
int plain_a(struct plain p);

#ifdef __cplusplus
}
#endif
#endif
