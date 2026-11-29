/* Parameters named with words Julia, or a generated wrapper's own text,
 * already uses (test_argument_names_live.jl). Every one is an ordinary
 * identifier in C and in C++. In Julia `_` and `__` cannot be read, `ccall`
 * and `cglobal` are syntax, and `Ptr`, `Cint`, `Base`, `GC`, `RepliBuild` and
 * `LIBRARY_PATH` are names the wrapper's function bodies are written with:
 * an argument of that name is read in their place. A parameter named like a
 * type its own signature names (`struct state *state`) is the same case.
 * `isa`, `in` and `where` are words Julia reads between two values, and
 * arguments like any other: they keep their names.
 *
 * Each function returns its arguments as decimal digits, first one highest,
 * so an argument bound to the wrong position shows. */
#ifndef ARGUMENT_NAMES_ARGS_H
#define ARGUMENT_NAMES_ARGS_H

#ifdef __cplusplus
#  define AN_NOEXCEPT noexcept
#else
#  define AN_NOEXCEPT
#endif

struct state { int n; };
struct Cfg { int v; };
enum Mode { MODE_A = 1, MODE_B = 2 };

int an_underscore(int _, int __) AN_NOEXCEPT;
int an_taken(int arg2, int _) AN_NOEXCEPT;
int an_ccall(int ccall, int cglobal) AN_NOEXCEPT;
int an_types(int Ptr, int Cint, int Ref, int NTuple) AN_NOEXCEPT;
int an_modules(int Base, int Core, int RepliBuild, int GC) AN_NOEXCEPT;
int an_own(int LIBRARY_PATH, int nothing, int missing) AN_NOEXCEPT;
int an_infix(int isa, int in, int where) AN_NOEXCEPT;
int an_keywords(int end, int begin, int function, int let, int local, int global) AN_NOEXCEPT;
int an_plain(int count, int read, int get, int size, int mod) AN_NOEXCEPT;

int an_state(struct state *state) AN_NOEXCEPT;
int an_cfg(struct Cfg Cfg) AN_NOEXCEPT;
int an_mode(enum Mode Mode) AN_NOEXCEPT;
double an_mixed(double ccall, const char *Cstring, int *Ptr) AN_NOEXCEPT;

/* Variadic: `ccall` more ints follow, and the sum of those comes back. */
int an_sum(int ccall, ...);

#ifdef __cplusplus
/* Not noexcept, so a thunk carries the call; and `noexcept` in so many
 * words, which the build reads off this line, so a plain call does. */
int an_thunked(int Base, int RepliBuild, int GC, int Ptr);
int an_direct(int Base, int Ptr, int _, int ccall) noexcept;

/* A class a factory makes: its member functions are called through the
 * owning Julia type, whose receiver the wrapper names `obj`, and a factory's
 * parameters are a constructor's, whose body calls `finalizer`. */
class Meter {
public:
    int add(int ccall, int _);
    int scaled(int Base) const noexcept;
    int take(int obj, int handle);
    int total;
};
Meter *make_meter(int ccall, int Ptr) noexcept;
Meter *make_meter_of(int finalizer, int handle, int obj) noexcept;
void destroy_meter(Meter *m) noexcept;
#endif

#endif
