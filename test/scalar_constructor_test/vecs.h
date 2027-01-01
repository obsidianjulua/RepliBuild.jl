#pragma once
#ifdef __cplusplus
extern "C" {
#endif
/* A vector as graphics code writes it: each component an anonymous union. */
typedef struct Vec3 {
    union { float x, r; };
    union { float y, g; };
    union { float z, b; };
} Vec3;
/* One anonymous union of whole structs, as GLM's SIMD vectors and quaternions. */
typedef struct Quad {
    union {
        struct { float x, y, z, w; };
        struct { float r, g, b, a; };
        float data[4];
    };
} Quad;
typedef enum Kind { KIND_A = 1, KIND_B = 5 } Kind;
/* An anonymous struct beside plain members of several types. */
typedef struct Mixed {
    Kind kind;
    union { struct { short lo, hi; }; short both[2]; };
    const char *text;
} Mixed;
/* Held as bytes. */
#pragma pack(push, 1)
typedef struct Packed { char tag; int value; double weight; } Packed;
#pragma pack(pop)
/* Two lists of as many scalars: nothing says which `Either(1, 2)` means. */
typedef struct Either { int kind; union { int i; float f; }; } Either;
/* A constructor would leave bytes unset. */
typedef struct Part { union { struct { float x, y; }; float data[3]; }; } Part;
/* A function of the struct's name with as many arguments (C and C++ keep them
   apart by the word `struct`). */
struct taken { union { struct { int x, y; }; struct { int r, g; }; }; };
int taken(int x, int y);
int taken_sum(const struct taken *t);
/* No union: the constructor was always there. */
typedef struct Plain3 { float x, y, z; } Plain3;

float vec_sum(const Vec3 *v);
float quad_sum(const Quad *v);
int mixed_ok(const Mixed *m);
double packed_sum(const Packed *p);
float plain_sum(const Plain3 *v);
int either_kind(const Either *e);
float part_x(const Part *p);
#ifdef __cplusplus
}
#endif
