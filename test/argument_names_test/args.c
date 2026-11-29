/* test_argument_names_live.jl; see args.h. */
#include "args.h"
#include <stdarg.h>
#include <string.h>

int an_underscore(int _, int __) AN_NOEXCEPT { return 10 * _ + __; }
int an_taken(int arg2, int _) AN_NOEXCEPT { return 10 * arg2 + _; }
int an_ccall(int ccall, int cglobal) AN_NOEXCEPT { return 10 * ccall + cglobal; }
int an_types(int Ptr, int Cint, int Ref, int NTuple) AN_NOEXCEPT
{
    return 1000 * Ptr + 100 * Cint + 10 * Ref + NTuple;
}
int an_modules(int Base, int Core, int RepliBuild, int GC) AN_NOEXCEPT
{
    return 1000 * Base + 100 * Core + 10 * RepliBuild + GC;
}
int an_own(int LIBRARY_PATH, int nothing, int missing) AN_NOEXCEPT
{
    return 100 * LIBRARY_PATH + 10 * nothing + missing;
}
int an_infix(int isa, int in, int where) AN_NOEXCEPT { return 100 * isa + 10 * in + where; }
int an_keywords(int end, int begin, int function, int let, int local, int global) AN_NOEXCEPT
{
    return 100000 * end + 10000 * begin + 1000 * function + 100 * let + 10 * local + global;
}
int an_plain(int count, int read, int get, int size, int mod) AN_NOEXCEPT
{
    return 10000 * count + 1000 * read + 100 * get + 10 * size + mod;
}

int an_state(struct state *state) AN_NOEXCEPT { return state->n + 1; }
int an_cfg(struct Cfg Cfg) AN_NOEXCEPT { return 2 * Cfg.v; }
int an_mode(enum Mode Mode) AN_NOEXCEPT { return 10 * (int)Mode; }
double an_mixed(double ccall, const char *Cstring, int *Ptr) AN_NOEXCEPT
{
    *Ptr = (int)strlen(Cstring);
    return 2 * ccall;
}

int an_sum(int ccall, ...)
{
    va_list ap;
    int total = 0;
    va_start(ap, ccall);
    for (int i = 0; i < ccall; i++) total += va_arg(ap, int);
    va_end(ap);
    return total;
}
