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

int Meter::take(int obj, int handle) { total -= 10 * obj + handle; return total; }

Meter *make_meter_of(int finalizer, int handle, int obj) noexcept
{
    Meter *m = new Meter;
    m->total = 100 * finalizer + 10 * handle + obj;
    return m;
}
Meter *make_meter(int ccall, int Ptr) noexcept
{
    Meter *m = new Meter;
    m->total = 10 * ccall + Ptr;
    return m;
}
void destroy_meter(Meter *m) noexcept { delete m; }
