/* Records of every kind a C wrapper emits, one with an anonymous union, so the
 * module exports `setproperties` (test_record_setters_live.jl). Built as C and
 * as C++. */
#ifdef __cplusplus
extern "C" {
#endif
struct name_map { unsigned int id; const char *name; };
struct plain { int type; double w; short v[3]; };
struct holds { struct plain p; unsigned char tag; };
struct op { int type; union { int reg; long long imm; }; };
#pragma pack(push, 1)
struct tight { char tag; int type; };
#pragma pack(pop)
union num { int i; float f; };

long long map_read(struct name_map m);
double plain_read(const struct plain *p, int which);
double holds_read(const struct holds *h, int which);
long long op_read(const struct op *o, int which);
int tight_read(const struct tight *t, int which);
int num_read(const union num *n);
#ifdef __cplusplus
}
#endif
