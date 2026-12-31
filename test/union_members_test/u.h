/* A union's members of every kind, and records with an anonymous one, built as
 * C and as C++ (test_union_members_live.jl). C writes them and checks what
 * Julia wrote. */
#ifndef UNION_MEMBERS_H
#define UNION_MEMBERS_H
#ifdef __cplusplus
extern "C" {
#endif

enum shade { S_NONE, S_RED, S_BLUE };
struct pt { int x, y; };
union num { int i; float f; };

union val {
    int i;
    unsigned char b;
    double d;
    enum shade k;
    struct pt p;
    float v[2];
    char text[8];
    struct pt two[2];
    enum shade ks[3];
    union num n;
    union num ns[2];
    short grid[2][3];
    const int *q;
    int *qs[2];
};

/* An anonymous union of a scalar, a record, an unnamed struct and an array. */
struct op {
    int type;
    union { int reg; long long imm; struct pt at; struct { float r, g, b; }; float data[3]; };
    int size;
};
/* The same in a record Julia holds as bytes. */
#pragma pack(push, 1)
struct tight { char tag; union { int reg; long long imm; struct { float r, g; }; }; short tail; };
#pragma pack(pop)

void val_put_k(union val *u);
void val_put_v(union val *u);
void val_put_text(union val *u);
void val_put_two(union val *u);
void val_put_ks(union val *u);
void val_put_ns(union val *u);
void val_put_grid(union val *u);
void val_put_ptrs(union val *u);
union val val_make(double d);
/* Whether member `which` holds what the probe wrote. */
int val_check(const union val *u, int which);

long long op_read(const struct op *o, int which);
struct op op_make(int type);
long long tight_read(const struct tight *t, int which);
int off_op(int which);
int off_tight(int which);

#ifdef __cplusplus
}
/* A class whose base has an anonymous union too, and one that owns memory. */
struct Base { union { float x, u; }; float w; };
struct Derived : Base { union { int y, v; }; int size() const; };
Derived make_derived(float x, int y);
int derived_sum(const Derived &d);

class Holder {
public:
    union { int left; float leftf; };
    int *heap;
    explicit Holder(int n);
    Holder(const Holder &o);
    ~Holder();
};
Holder make_holder(int n);
#endif
#endif
