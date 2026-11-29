// The same source as C++, and what only C++ has (test_argument_names_live.jl).
#include "args.c"

int an_thunked(int Base, int RepliBuild, int GC, int Ptr)
{
    return 1000 * Base + 100 * RepliBuild + 10 * GC + Ptr;
}

int an_direct(int Base, int Ptr, int _, int ccall) noexcept
{
    return 1000 * Base + 100 * Ptr + 10 * _ + ccall;
}

int Meter::add(int ccall, int _) { total += 10 * ccall + _; return total; }
int Meter::scaled(int Base) const noexcept { return total * Base; }

Meter *make_meter(int ccall, int Ptr) noexcept
{
    Meter *m = new Meter;
    m->total = 10 * ccall + Ptr;
    return m;
}
void destroy_meter(Meter *m) noexcept { delete m; }
