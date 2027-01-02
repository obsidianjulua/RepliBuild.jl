/* Fixture for test/test_c_records_live.jl: types of a C library's public header
   that no source file of it uses, which `[types] records` asks for. */
#ifndef CREC_H
#define CREC_H

struct a_req { int kind; int a; };
struct b_req { int kind; double b[5]; };

/* For callers: storage big enough for any request (libuv's uv_any_req). */
union any_req { int kind; struct a_req a; struct b_req b; };
typedef union any_req any_req_t;

/* A struct with no tag, and an enum. */
typedef struct { short tag; int list[3]; } slots_t;
enum crec_mode { CREC_OFF = 0, CREC_SLOW = 3, CREC_FAST = 9 };
/* A typedef of a number. */
typedef unsigned short crec_port;

/* In no recipe of the test: stays out of the wrapper. */
struct not_asked { long x; };
/* Declared and defined nowhere. */
struct never_defined;

int req_fill(void *storage, int kind);
double req_sum(const void *storage);
int slots_fill(void *storage);
/* Writes a `struct sockaddr_in`, as getsockname() does. */
int addr_fill(void *storage, int port);

#endif
