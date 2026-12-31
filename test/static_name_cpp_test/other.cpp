// File-local functions with the exported ones' names and parameter lists, and
// other return types.
#define PRIVATE __attribute__((noinline))
PRIVATE static int sx_half(double v) { return (int)v + 100; }
namespace { PRIVATE float sx_quarter(double v) { return (float)v + 7; } }
extern "C" { PRIVATE static int sx_linked(double v) { return (int)v + 1; } }
// A member of a type local to a function: clang writes its bare name alone.
int sx_use_local(int k) {
    struct Local { int k; PRIVATE int sx_member(int x, int y) { return x * y + k; } };
    return Local{k}.sx_member(k, 2);
}
int sx_use_other(double v) { return sx_half(v) + (int)sx_quarter(v) + sx_linked(v); }
