# Call the wrapper

`wrap` writes an ordinary Julia module beside the library it calls. This page
is how the library's functions, types and objects look from Julia.

## Load it

```julia
include("path/to/project/julia/Mathlib.jl")
using .Mathlib

ml_dot(ml_vec2(1.0, 2.0), ml_vec2(3.0, 4.0))
```

After [`register`](use.md), load it by name instead, from any session:

```julia
M = RepliBuild.use("mathlib")       # or:  using Mathlib
```

Three rules:

- **Never edit the generated file.** `wrap` overwrites it. Change the TOML, or
  write your own code in your own module.
- **Keep the files in `julia/` together.** The module finds its library beside
  itself.
- **Load a wrapper at the top level** of a script or the REPL, not inside a
  function that then calls into it. That fails with `method too new to be
  called from this world context`; if you must, call through
  `Base.@invokelatest M.f(x)`.

## Find your way around

```julia
names(Mathlib)            # everything the module exports
?ml_normalize             # a function's Julia signature and its C argument types
methods(ml_dot)           # the argument types it accepts
```

Everything is exported, with one exception: a name that Julia itself already
uses. A C type called `Number` is `Mathlib.Number`, never plain `Number`.
`wrap` prints those names when it writes the module.

**A few names cannot be used as the library spells them**, and are given
another. `wrap` prints each one, with the reason, on a line starting `names:`.

| The library has | The wrapper has | Because |
|:----------------|:----------------|:--------|
| A function `String`, `Ptr`, `Cint` | `String_`, `Ptr_`, `Cint_` | The name is a Julia type |
| A function `eval`, `include`, `ccall` | `eval_`, `include_`, `ccall_` | Julia reserves the name |
| A function or method `nothing`, `LIBRARY_PATH` | `nothing_`, `LIBRARY_PATH_` | The wrapper's own code uses the name |
| A struct `Integer`, `Bool` | `c_Integer`, `c_Bool`, with methods `c_Integer_get` | The wrapper's own code uses the name |
| A value `Symbol` of `enum Kind` | `Kind_Symbol` | The wrapper's own code uses the name |
| A global `conf` beside `struct conf`, or a function `pool(void)` beside `struct pool` | `conf_()` (its address is still `conf_ptr()`), `pool_()` | `conf()` and `pool()` make the zeroed struct |
| A function `pair(int a, int b)` beside `struct pair { int a; int b; }` | `pair_(1, 2)` | `pair(1, 2)` makes the struct from its fields |

A type or enum value is named without a doubled or a trailing underscore: a C
`struct lone__s` is `M.lone_s`. Where a library has two names that only this
would make one, each keeps its own spelling: `struct pt_s` and `struct pt__s`
are `M.pt_s` and `M.pt__s`. `wrap` lists those names.

A type answers to its `typedef` names as well as to its tag. With `typedef
struct uv_loop_s uv_loop_t;`, `M.uv_loop_t` and `M.uv_loop_s` are the same type,
so write the one the library's documentation uses:

```julia
loop = Ref{uv_loop_t}()
M.struct_size(:uv_loop_t)
```

A `typedef` of a number or a pointer is bound to the Julia type the calls take
for it: with `typedef pthread_t uv_thread_t;` and `typedef int uv_file;`,
`M.uv_thread_t` is `Culong` and `M.uv_file` is `Cint`; `typedef struct node
*node_ptr;` gives `M.node_ptr`, which is `Ptr{node}`. So the storage a function
fills is written with the header's own name:

```julia
thread = Ref{uv_thread_t}(0)
M.uv_thread_create(thread, entry, arg)
```

A `typedef` of a function pointer, an array or `void` has no name in the wrapper.

A `typedef` name that something else in the wrapper already has (a function, an
enum value, another struct), that Julia has itself (`Dict`), or that means
different types in different files of the library is not bound; `wrap` lists
those, and the type's own name still works. A `typedef` no source file of the
library uses is missing too. A library built with RepliBuild 5.1.0 or earlier
gets its `typedef` names when it is built again.

Other names that Julia also has are kept: a function `length`, `open` or
`string`, or a struct `Task`, is `M.length`, `M.open`, `M.string`, `M.Task`.
To choose a function's name yourself, use [`[wrap.rename]`](toml.md#Names),
with the library's name as the key (`String`, not `String_`).

**A function the wrapper cannot call safely is still defined.** Calling it
raises an error that starts with `ABI Safety Trap` and gives the reason: a
`long double` passed by value, a struct whose layout could not be settled, a
function the library has no debug information for. The rest of the module is
unaffected. To list them:

```julia
filter(l -> occursin("Safety Trap", l), readlines("julia/Mathlib.jl"))
```

## How C types appear

| C | Julia |
|:--|:------|
| `int`, `long`, `size_t`, `uint8_t`, `unsigned char`, … | Pass any `Integer`. It is converted, and checked for range. |
| `int32_t`, `uint8_t`, … | `Int32`, `UInt8`, … |
| `char` by value | Pass any `Integer` from -128 to 255. A `char` result is a `Cchar`. |
| `double`, `float` | Pass any `Real`: `2`, `1//3`, `pi`. It is rounded to the C type, and a value too large for a `float` is `Inf`. In a C++ wrapper, overloads can narrow this (see [Overloads](#Overloads-and-default-arguments)). |
| `bool` | `Bool` |
| `const char*` argument | A `String` |
| `char*` argument | A byte buffer the function may write into, never a `String` (see [Strings](#Strings)) |
| `char*` result | A `String`, or `nothing` for NULL |
| `long double` | Not supported (see [`long double`](#long-double)) |
| `struct S` by value | The struct `S` |
| `S*` | `Ref(s)`, or a `Ptr{S}` |
| `void*` | `Ptr{Cvoid}` |
| An enum | Its own type, with its values as constants |
| A function pointer | `Ptr{Cvoid}`; make one with `@cfunction` |
| A macro from `[wrap.macros]` | A function: `ML_VERSION()`, `lua_pop(L, 1)` |

Each function's docstring states exactly what it takes.

## Structs

A struct is a Julia struct with the same fields:

```julia
v = ml_vec2(3.0, 4.0)
v.x                        # 3.0
ml_vec2()                  # every field zero
```

Structs are **immutable values**, because C passes them by value. `v.x = 9.0`
is an error. Make a new one instead, with `ml_vec2(9.0, v.y)` or as a changed
copy:

```julia
v = M.with(v; x = 9.0)           # any C wrapper (`M` is the module)
v = setproperties(v; x = 9.0)    # any C++ wrapper
v = setproperty(v, :x, 9.0)      # one member, where `setproperties` is
```

A C wrapper has `setproperties` and `setproperty` too when its library has a
struct with an unnamed union or struct inside it, with bitfields, or with a
layout Julia cannot give a struct (`#pragma pack`). They then work on every
struct of the module, as `with` does.

A struct whose members leave gaps between them shows the gaps as fields
(`_pad_0`, `_pad_tail`). Give the members alone and they are zero:

```julia
op = cs_opt_mnem(3, p)     # struct { unsigned int id; const char *mnemonic; }
```

The constructor with every field, gaps included, works too. It is the only one
where the library has a function of the struct's name that takes as many
arguments as the struct has members; `wrap` names such structs.

A struct whose members are behind an unnamed union takes the values of the
members C lists first, as C++'s `vec3{1, 2, 3}` does:

```julia
v = vec3(1, 2, 3)          # struct { union { float x, r; }; union { float y, g; }; ... }
v.y, v.g                   # 2.0f0, 2.0f0
```

So does a packed struct. There is no such constructor where the union could as
well take other types (`union { int i; float f; }`) or the library has a
function of the struct's name with as many arguments: `wrap` names those
structs, and `setproperties(T(); i = 1)` makes one.

**The text in a `char name[32]` member** is read with `RepliBuild.text`. The
member itself is the tuple of its bytes, as a `uint8_t raw[32]` is:

```julia
RepliBuild.text(insn.mnemonic)     # "mov", up to the first NUL
RepliBuild.text(rec.names, 16)     # a String per row, from char names[4][16]
```

**A struct argument takes the struct. A pointer argument takes a `Ref`.**

```julia
ml_dot(v, v)               # double ml_dot(ml_vec2 a, ml_vec2 b)

r = Ref(v)                 # ml_status ml_normalize(ml_vec2 *v)
ml_normalize(r)
r[]                        # the value the function wrote: ml_vec2(0.6, 0.8)
```

Passing a bare struct where a pointer is expected is a `MethodError`.

**A struct of a system header** (`struct sockaddr_in`, `struct tm`,
`pthread_mutex_t`) that a function takes by pointer works the same way:

```julia
r = Ref(sockaddr_in())                  # int uv_ip4_addr(const char *ip, int port, struct sockaddr_in *addr)
uv_ip4_addr("127.0.0.1", 8080, r)
ntoh(r[].sin_port)                      # 8080
```

**A type the wrapper has no layout for** can only be pointed at. That is one the
library only declares (`struct ctx;`), and one of the C++ standard library behind
a pointer (`std::optional<int> *`). `T()`, `Ref{T}()`, `zeros(T, 1)` and an array
of them at any pointer parameter are an `ArgumentError` that says what to do: use the `Ptr{T}` a library
function returned, or, where the wrapper knows the size, allocate the bytes
yourself:

```julia
buf = zeros(UInt8, struct_size(:optional_int))
GC.@preserve buf parse_digit(UInt8('7'), Ptr{optional_int}(pointer(buf)))   # bool parse_digit(char, std::optional<int>*)
```

A struct of your own that mirrors a C one must not have such a type as a field: it
takes no room there, and `wrap` cannot see your struct to refuse it at every call.
Use the bytes, `NTuple{n, UInt8}` with `n` from `struct_size`.

**A struct whose layout Julia cannot reproduce** (unusual packing, some
bitfields) has no named fields. It holds the raw bytes, and the wrapper gives
it a getter and a setter per field. `wrap` warns when it does this, and
`names(M)` shows the accessors. Without bitfields its members read as another
struct's do: `x.points[2].y` for an array of structs, `unsafe_load(x.first)`
for a pointer to one, and `setproperty(x, :points, (p, q))` for a changed copy.
A pointer to a C union, or to a type only declared, is a `Ptr{Cvoid}` there,
and text (`char *`) is a pointer for `unsafe_string`.

**A member whose C name Julia keeps for itself** has two names, and both work:
C's `int type;` is `x.type` and `x.type_`. `fieldnames` shows `type_`, and
`propertynames(x)` (what tab completion offers) lists both.
Members whose names differ only in underscores (`_` and `__`, `a_b` and
`a__b`) are each read under their own C name.

**A struct the library aligns to more than 16 bytes** (`_Alignas(64)`,
`alignas(32)`; xxHash's `XXH3_state_t` is one) cannot be placed by Julia,
which aligns what it stores to 16 bytes at most. `Ref(s)` is storage at the
struct's alignment, so the usual way works:

```julia
r = Ref(XXH3_state_s())    # 64-byte aligned
XXH3_64bits_reset(r)
```

A pointer into a struct of your own that holds one, or into an array of them,
is usually not aligned, and the call is then an `ArgumentError` before the
library runs (it would crash the process otherwise). Use `Ref(s)`, or what the
library allocates (`XXH3_createState()`).

A struct the library aligns to exactly 16 bytes (a SIMD vector type, an
`alignas(16)` struct, one holding a `long double`) is placed right by `Ref(s)`
and in an array already. Inside a struct of your own it can land 8 bytes off,
and a pointer to it there is refused the same way: put it at a multiple of 16
in your struct, or pass a `Ref` of a copy.

**Unions** hold their bytes and have a getter and a setter per member:
`get_U_m(u)` and `set_U_m!(u, v)` in a C wrapper, `get_m(u)` and
`set_m!(u, v)` in a C++ wrapper. `U()` makes a zeroed one. A setter converts
what it is given (`set_U_i!(u, 5)`), and an array member is a tuple. A member
with no accessor is named in a comment above the union in the wrapper.

**An unnamed union or struct inside another** gives its members to the struct
around it, as in C. For `struct op { int kind; union { int reg; long long imm; }; };`:

```julia
o.imm                                # read
o = M.with(o; kind = 2, imm = -5)    # a changed copy, C wrapper
o = setproperties(o; imm = -5)       # the same, C or C++ wrapper
M.member_offset(:op, :imm)           # C's offsetof(struct op, imm)
```

**Bitfields** have a getter and a setter per field: `get_f(s)`, and
`set_f(s, v)`, which returns a new struct, in a C wrapper; `set_f!(s, v)`,
which changes it, in a C++ wrapper. A signed field (`int level : 7`) reads as
a signed number, and its setter takes the values the field can hold.
A `bool` field takes `true`, `false` or any integer, and as in C every integer
but zero is `true`. The other members of a struct with bitfields have a getter
and a setter of the same names, arrays included (an array is a tuple), except
an array of structs or enums:

```julia
r = set_ids(set_symbol(r, 12), (1, 2, 3))     # C: unsigned short symbol, ids[3];
r = with(r; symbol = 12, visible = 1)         # several at once, C wrapper
r.symbol                                      # C wrapper
set_symbol!(r, 12)                            # C++ wrapper
```

## Enums

```julia
ml_normalize(Ref(ml_vec2(0.0, 0.0))) == ML_EDOM     # true
Int(ML_EDOM)                                         # 1
ml_status(1)                                         # ML_EDOM
```

An enum is its own type, and its values are constants in the module. As in C,
any integer of the right size is a valid value: `ml_status(7)` works, and
prints as `ml_status(0x00000007)` because it has no name. Values combine with
`|`, `&` and `xor`, and an `Int` is accepted where a field or argument wants
the enum. A struct's integer field takes an enum value the same way:
`with(options(); flags = OPT_STACK)`, or `setproperties` in a C++ wrapper.

An enum whose values are bit flags is a plain integer type with named
constants. Combine them with `|`; an argument of that type in a C wrapper
takes any integer that fits, `0` for "none" included.

An enum with no name, `enum { UL_OFF, UL_SINGLE };`, gives its values as
constants of type `Cint`, as C gives them (`UL_SINGLE` is `Cint(1)`); one
with a value too large for a `Cint` keeps the integer type the compiler gives
it. A value whose name the module already uses for something else is left
out, and `wrap` says which.

When a value's name is also the name of a type, a function or another enum's
value in the same module, it gets its enum's name in front: with a C++ class
`Rect` and an `enum class Kind { Circle, Rect }`, the values are `Circle` and
`Kind_Rect`. A comment above the enum in the wrapper lists these.

## Strings

- A `const char*` argument takes a Julia `String`.
- A `char*` argument without `const` is a buffer the function may write into,
  and it does not take a Julia string: a `String` cannot be changed, and one
  string can be shared by many places in your program (a string literal is the
  same object every time its line runs), so the function would change all of
  them. Passing a `String`, a `SubString`, a `Symbol` or `codeunits(s)` there
  raises an `ArgumentError` that says what to pass instead. Pass a byte buffer,
  with room for what the function writes and a zero byte at the end of any text
  you give it:

  ```julia
  buf = Vector{UInt8}("hello\0")      # the text, and the zero byte C ends it with
  M.upcase(buf)                        # void upcase(char *s)
  GC.@preserve buf unsafe_string(pointer(buf))   # "HELLO"

  out = zeros(UInt8, 32)
  n = M.copy_name(out, length(out))    # size_t copy_name(char *dst, size_t cap)
  String(out[1:n])                     # "ada"
  ```

  A `Ptr`, a `Ref` and `C_NULL` pass as before.
- A `char*` result is copied into a `String`, up to its zero byte. A NULL result
  is `nothing`. Where another parameter holds its length, name it in
  [`[wrap.lengths]`](toml.md#Results-with-a-length).
- If the caller must free the result, say so in
  [`[wrap.cstring_owned]`](toml.md#Strings-the-caller-must-free), and the
  wrapper frees it after copying.
- Every such function also has a `<name>_ptr` version that returns the raw
  pointer and frees nothing, for when you need the pointer itself. The result
  goes where C takes a `char*`, a `void*` included: `M.lib_free(M.lib_text_ptr(3))`.

## `long double`

Julia has no `long double` type, so a function that takes a `long double` or
returns one cannot be called. The wrapper still defines it, and calling it
raises an error saying so:

```julia
M.mx_half(3.0)    # long double mx_half(long double x);
# ERROR: ABI Safety Trap: cannot call 'mx_half'. It takes `long double` x by value
# and returns `long double`. …
```

The message names each place the function has one (the parameter, or the
return). A C++ function that takes or returns `__float128` is refused the same
way. Building the library with other flags does not change this: `long double`
is a type, not a missing declaration.

A pointer to a `long double` is not affected: it is a `Ptr{Cvoid}`.

To call the function anyway, give it a version that takes and returns
`double`. Leave the original out with
[`[wrap] exclude_symbols`](toml.md#Leaving-things-out), and add a
[`[wrap.macros]`](toml.md#Macros) entry of the same name with `double` types.
RepliBuild then compiles a small function that converts the arguments and the
result:

```toml
[wrap]
exclude_symbols = ["mx_half"]
shim_headers = ["mathx.h"]          # the header that declares mx_half

[wrap.macros.mx_half]
ret  = "double"
args = ["double"]
```

```julia
M.mx_half(3.0)    # 1.5
```

The values pass through a `double`, so digits a `long double` keeps beyond a
`double`'s are lost. If you do not need the function, `exclude_symbols` alone
leaves it out of the wrapper. Building the library again is needed after
adding the macro, since the function is compiled into it.

## Variadic functions

Each combination listed in [`[wrap.varargs]`](toml.md#Variadic-functions) is
its own function, named after its extra argument types:

```julia
ml_log("hello\n")                                 # fixed arguments only
ml_log_Cint("n=%d\n", 7)
ml_log_Cstring_Cdouble("%s=%g\n", "pi", 3.14)
```

## Callbacks

A function-pointer parameter takes a `Ptr{Cvoid}`. Create it with
`@cfunction`; the wrapper function's docstring shows the exact call for that
callback's signature.

```julia
function on_progress(done::Cint, user::Ptr{Cvoid})::Cint
    println("done: ", done)
    return 0
end

cb = @cfunction(on_progress, Cint, (Cint, Ptr{Cvoid}))
run_with_progress(cb, C_NULL)
```

The Julia function must be a named top-level function, not a closure.

A struct can hold a callback too. Its field is a `Ptr{Cvoid}`, and the struct's
own docstring (`?input`) shows the call for each one:

```julia
# struct input { void *user; int (*read)(void *user, unsigned at); };
on_read(user::Ptr{Cvoid}, at::Cuint)::Cint = 0

source = input(C_NULL, @cfunction(on_read, Cint, (Ptr{Cvoid}, Cuint)))
```

Some callbacks have no such line, and the docstring says why: a variadic one, or
one that passes a struct by value in a way `@cfunction` does not. Write those in
C.

If the library calls your function from a thread of its own while your call
waits, name the function that waits in the recipe: see the next section.

## Functions that wait

Some functions do not return until something else has happened: another thread
is done (`uv_thread_join`), a lock is free, data has arrived, an event loop has
run all its callbacks (`uv_run`). Name those in the recipe and wrap again:

```toml
[wrap]
blocking = ["uv_run", "uv_thread_join", "uv_*_wait", "leveldb::DB::~DB()"]
```

You call them exactly as before. What changes is that Julia's other threads keep
running while the call waits:

```julia
work(req::Ptr{Cvoid})::Cvoid = (push!(LOG, rand(1000)); nothing)      # runs on a thread of the library

M.uv_queue_work(loop, req, @cfunction(work, Cvoid, (Ptr{Cvoid},)), after)
M.uv_run(loop, M.UV_RUN_DEFAULT)                                       # returns when the work is done
```

Without the key this can hang, with no error and no CPU use. Julia's garbage
collector stops every thread for a moment, and it cannot stop one that is inside
an ordinary call to C. So as soon as `work` needs a collection it waits for the
thread in `uv_run`, which waits for `work`. No callback is needed for it: a
second Julia task that allocates while it holds the lock your call is waiting
for hangs the same way. It may work for a long time first, since not every
allocation collects.

A C++ object can wait too, in its destructor. Name the destructor
(`"ns::Pool::~Pool()"`), and every way the wrapper ends such an object is
covered: when Julia collects it, `RepliBuild.release!(x)`, and the class's
delete function. Name it for the class you hold: an object you have as a
`ManagedDB` is ended as a `DB`, whatever class derives from it.

Two things to mind:

- **During such a call the garbage collector can run.** Objects you pass
  (a string, a vector, a `Ref`) are kept for you. Memory you hand over as an
  address you took yourself is not:

  ```julia
  GC.@preserve buf M.read_all(fd, pointer(buf), length(buf))
  ```

  That was always the rule. With an ordinary call, leaving it out often went
  unnoticed.
- **A function that jumps out of the call must not be made this way**, such as
  `luaL_error` or `png_error`: Julia would go on believing the thread is still in
  C. RepliBuild recognises a function that never returns to its caller and leaves
  its call as it was, and `wrap` names it. It cannot recognise one that returns
  sometimes and jumps at other times (`luaL_checkinteger`): do not name those,
  unless the function they jump back into (`lua_pcall`) is named too, which `"*"`
  does. A library built with an older RepliBuild has to be built again first;
  `wrap` says so.

`"*"` names every function. The cost is under a nanosecond per call, but the two
points above then hold for all of them.

## Memory the library allocated

Free it with the library's own function. For a buffer the library got from
`malloc`, use the wrapper's `M.libc_free(ptr)`.

Do not use Julia's `Libc.free` on memory the library allocated. On Windows the
library and Julia use different C runtimes, and freeing across them crashes.
`Libc.free` is for memory you got from `Libc.malloc`.

## The system functions a library calls

A wrapped library runs with the libraries it was linked with, as it does in a C
program. When it calls `expf` or `pow` it gets the system's, not the ones that
come with Julia, so its results are the same to the last digit, and `errno` is
set as C sets it. (Name `m` in [`link_libraries`](toml.md#Libraries-it-links)
when the library uses `<math.h>`: one that does not say so gets Julia's.)

One exception: when Julia runs with another memory allocator in place of the
system's (jemalloc or tcmalloc through `LD_PRELOAD`), a wrapped library uses
that allocator too, and its math functions are then Julia's, which can differ
in the last digit and do not set `errno`. A warning says so when the first
wrapper loads. Anything else put in front with `LD_PRELOAD` does not reach a
wrapped library.

## Pointers

A function that returns `T*` returns a `Ptr{T}` when the wrapper has the type
`T`, and a `Ptr{Cvoid}` otherwise. A typed pointer says what it points at, not
who owns it: memory the library owns stays the library's.

## Global variables

A global variable has an accessor function that returns its value, and a
`<name>_ptr` accessor that returns its address. A global named like a struct
(`extern const struct conf *conf;`) has its value accessor renamed, `conf_()`,
since `conf()` makes a zeroed `conf`; the address accessor is still
`conf_ptr()`.

In a C++ wrapper a global inside a namespace or a class is named with its
scope, as a function is: `cfg::depth` is `cfg_depth()`, and a public static
member `geo::Vec3::live_count` is `geo_Vec3_live_count()`. A private or
protected static member has no accessor, and neither does a `constexpr`
member, which has no storage to read. A global whose type is a C++ library
type (`std::string`) has the `_ptr` accessor only.

Each instance of a variable template is a variable of its own, named with its
template arguments: `cfg::slot<int>` is `cfg_slot_int()` and `cfg::slot<cfg::Key>`
is `cfg_slot_cfg_Key()`. An older RepliBuild gave all of them the one name
`cfg_slot()`, which read an arbitrary one of them; that name is gone. When two
instances come out as the same Julia name, neither has an accessor and `wrap`
names both. An instance of a `thread_local` variable template has accessors
that raise an error saying so.

A thread-local global (`_Thread_local`, `__thread`, C++ `thread_local`) has
one instance per thread, and its accessors read the instance of the thread
that calls them. An address from `<name>_ptr()` belongs to that thread: use
it before your task yields, since a task can move to another thread there. A
C++ static member declared `thread_local` has accessors that raise an error
saying so. A library built with an older RepliBuild gives every thread the
first caller's instance; [build it again](support.md#After-you-update-RepliBuild).

## Sizes and offsets

```julia
M.struct_size(:ml_vec2)              # 16
M.member_offset(:ml_vec2, :y)        # 8
```

These are not exported; call them with the module's name. They take the
numbers from the compiled library, so use them rather than writing a size or
offset into your code. An unknown name raises an error; `M.STRUCT_SIZES` and
`M.STRUCT_OFFSETS` hold every name they know.

A member is named as the struct's field is. Where that differs from the C
name, both work: C's `int type;` is the field `type_`, and
`M.member_offset(:cJSON, :type_)` and `M.member_offset(:cJSON, :type)` give
the same offset.

`M.LIBRARY_PATH` is the library file the wrapper calls, and
`M.BUILD_GENERATOR` the RepliBuild version that wrote it.

---

# C++

## Names

A function is named after its namespace, class and name, joined with `_`:

| C++ | Julia |
|:----|:------|
| `shapes::midpoint(a, b)` | `shapes_midpoint(a, b)` |
| `shapes::Rect::area()` | `shapes_Rect_area(rect)` |
| `shapes::Rect::Rect(w, h)` | `shapes_Rect_Rect(storage, w, h)` |
| `shapes::Rect::~Rect()` | `shapes_Rect_destroy_Rect(rect)` |
| `hol::Box<double>::get()` | `hol_Box_double_get(box)` |

**A method takes the object first**, as a pointer. To choose your own names,
use [`[wrap.rename]`](toml.md#Names).

**An operator is named with a word**: `Vec3::operator<` is
`Vec3_operatorless(a, b)`, `operator[]` is `Vec3_operatorindex(v, i)` and
`operator()` is `Vec3_operatorcall(v, x)`. `names(M)` lists the ones your
wrapper has.

## Objects

Most C++ libraries hand you objects through functions that return a pointer.
Use that pointer as the first argument of the class's methods, and give it
back to the library's own function when you are done:

```julia
r = shapes_make_rect(2.0, 3.0)        # Shape* make_rect(double, double)

shapes_Rect_area(r)                   # 6.0
shapes_Shape_rename(r, "door")
shapes_Shape_name_abi_cxx11(r)        # "door"
shapes_Rect_scale(r, 0.5)

shapes_destroy_shape(r)               # the library's own release function
```

A method of a base class takes a pointer to a derived object as it is.

### Let Julia free the object

For a class the library can delete, the wrapper defines an owning type,
`Managed<Class>`. Wrap the pointer in it and Julia's garbage collector deletes
the object when nothing refers to it any more:

```julia
s = ManagedShape(shapes_make_rect(2.0, 3.0))
shapes_Rect_area(s)                   # pass it wherever the pointer goes
```

Wrap a pointer only if you own the object and it came from the library's
allocator. Do not wrap an object the library still owns (a body that belongs
to a physics world, for example), and do not also free it yourself.

A pointer does not keep its owner alive. Julia may delete an object it owns
as soon as your code no longer mentions it, which can be before its variable
goes out of scope. That holds for a pointer to the object, and for a pointer
to anything the object owns (an executor that belongs to a runtime, a node
that belongs to a document). While you use such a pointer, hold the owner:

```julia
rt = M.ManagedRuntime()
ex = M.runtime_executor(rt)          # a pointer into what rt owns
GC.@preserve rt begin
    M.executor_run(ex)               # rt cannot be deleted in here
end
```

For an `extern "C"` function, or a `noexcept` C++ function, that returns a
pointer to such a class, the wrapper also defines `<function>_safe`, which
returns the `Managed` object directly.

A class has a `Managed` type when the library has a release function for it (a
function taking a pointer to the class whose name contains delete, destroy or
free), or when the class has a virtual destructor.

### Make an object with `new`

For a class that is not plain data (it has a destructor, a virtual method,
or a member that owns memory, like a `std::string`), the owning type also
takes the class's constructor arguments: it makes the object with C++ `new`,
so the class's own `operator new` runs, and deletes it when Julia collects
it.

```julia
n = ManagedNode(5)                    # new gu::Node(5): its `tag` takes its default, 7
gu_Node_value(n)                      # 5
gu_node_value(n)                      # a function taking `const Node&` takes it too
gu_Tagged_tag(n)                      # so does a method of its base class: 7

RepliBuild.release!(n)                # delete it now; the garbage collector then does nothing
```

One method covers every constructor, and every call that leaves default
arguments out. A class whose source declares no constructor at all is made with
no arguments, as `new Lock()` makes one in C++: `ManagedLock()`. A package built
with RepliBuild 5.1.0 or earlier needs a rebuild for that. A class that is plain data (only numbers and pointers, no
destructor) has no such method: make it as a Julia value, `Rect(2, 3)` for
its fields or its constructor wrapper on a `Ref`. `wrap` lists the classes
it makes with `new` and the ones it treats as plain data.

Using an object after `release!` is an error, not a crash.

### Construct an object yourself

A constructor wrapper builds the object in memory you provide, like placement
`new` in C++:

```julia
p = Ptr{Counter}(Libc.malloc(Shapes.struct_size(:Counter)))

shapes_Counter_Counter(p, 3)          # Counter::Counter(int)
shapes_Counter_next(p)                # 3
shapes_Counter_next(p)                # 4

shapes_Counter_destroy_Counter(p)     # Counter::~Counter(): runs the destructor, keeps the memory
Libc.free(p)                          # the memory was yours
```

Two destructor wrappers exist, and they do different things:

| Name | Does | Use it on |
|:-----|:-----|:----------|
| `Class_destroy_Class(p)` | Runs the destructor. Does not free the memory. | An object you constructed in your own memory. |
| `Class_delete_Class(p)` | Runs the destructor **and frees the object** (C++ `delete`). | An object that came from `new`. Never free it again afterwards. |

A class may have only one of the two: a class with a virtual destructor often
has only `delete`. `wrap` names those classes, and each function's docstring
says which kind it is.

Where the class has a virtual destructor, both end the object as the class it
really is, as `delete p` and `p->~Class()` do in C++, and so does a `Managed`
object. So a pointer to a base class is enough:

```julia
db = M.open_database("file.db")       # Database*, really an object of a hidden subclass
M.Database_delete_Database(db)        # delete db: the subclass's destructor, then Database's
```

A package built with RepliBuild 5.1.0 or earlier needs a rebuild for this.
Where the build could not make the call (a class no header of the library
declares, or one with a private destructor), the function runs `Class`'s own
destructor, and its docstring says so; for an abstract class it is an error
that says how to end the object.

!!! warning "`Rect()` is not a constructor"
    Every struct type has a zero-argument form that returns a value with all
    bytes zero. For a C++ class that is not a constructed object: no
    constructor has run. Calling a virtual method on it is an `ArgumentError`
    that says so, but any other function that uses the object may crash or
    answer nonsense. Make objects with `Managed<Class>(args...)`, the
    constructor wrapper or a library function.

### Factory functions

When the library has a free function named `create_…`, `new_…`, `make_…`,
`alloc_…`, `init_…` or `build_…` that returns a pointer to a class, the
wrapper may turn that class into a Julia type you construct directly:
`M.Rect(2.0, 3.0)` calls the factory, the class's methods get short forms
(`M.area(r)`), and the object is deleted by the garbage collector.
`methods(M.Rect)` shows whether your wrapper has this.

When two factories of one class take the same argument types, name the one you
want: with `make_animal(int)` and `make_animal_doubled(int)`,
`M.Animal(Val(:make_animal), Cint(4))` and
`M.Animal(Val(:make_animal_doubled), Cint(4))` call each, and a bare
`M.Animal(Cint(4))` is a `MethodError` that lists both. The type's docstring
names them.

## What a pointer argument accepts

In a C++ wrapper, every pointer parameter, every reference and the object of a
method is checked before the C++ function runs. Each accepts:

| You pass | Accepted for |
|:---------|:-------------|
| A `Ptr` of any type, including `C_NULL` | Everything |
| `Ref(x)` or `Ref(array, i)`, where `x` is a number, a struct, a union or a bitfield record | Every pointer except a function pointer; a struct of the library only where its class goes (below) |
| A `Managed` object, an object made by a factory, a container such as `CppVector`, or your own type that defines `Base.unsafe_convert(::Type{Ptr{Cvoid}}, x)` | A pointer to an object of its class, and `void*` |
| A union or bitfield record itself: `M.Flags_get_level(f)` | A pointer to an object, and `void*` |
| A smart pointer a function returned (`std::shared_ptr<Box>`) | A pointer or reference to the `Box` it points at, the object of a `Box` method, and a reference to the smart pointer itself |
| An `Array`, or a contiguous view, of `T` | `T*` where `T` is data (`const int*`), and `void*` |
| A string | `const char*`, and byte pointers such as `const unsigned char*` |
| A byte buffer (`Vector{UInt8}`) | `char*`, `const char*`, and byte pointers |
| A `@cfunction` pointer | A function pointer |

A reference to a class that other classes of the library derive from
(`const Shape&`, `Shape&`) takes an object of that class or of any class
derived from it, in each of the forms above: a `Ptr{Circle}`, `Ref(circle)`,
a `Circle` a function returned, a `Managed` or factory `Circle`, a smart
pointer to a `Circle`. An untyped `Ptr{Cvoid}` passes there too, as your word
that it points at a `Shape`. Where the base is not at the start of the derived
object (the second base of a class with two), the address passed is the
base's part of the object, so `count_of(item)` for
`int count_of(const Counted&)` reads the item's `Counted`. A virtual base is
the one exception: its place is read from the object, so pass
`Derived_as_Base(x)` ([Inheritance](@ref)), and the error says so. An object of
a class that is not derived from it is a `MethodError`.

An object of one class is refused where C++ takes another, as a C++ compiler
refuses it. Where a function takes a `std::string&`, a `Box*` or the object of
a `Box` method, an object of a class that is not that class and does not derive
from it is an `ArgumentError` that names both:

```julia
p = M.ManagedPadded(5)
M.fr_string_ref(p)             # long string_ref(std::string& s)
# ERROR: ArgumentError: a `ManagedPadded` (a C++ `fr::Padded`) was passed where C++ takes a `basic_string<char, …>` …
```

- An object of a derived class passes, at its base's part of the object.
- C++ may convert the object by itself (a `padded_string` to its view). The
  wrapper does not: call the conversion (`M.fr_Padded_operator_fr_View(p)`) and
  pass what it returns.
- A `Ref` is checked the same way: one of another struct, or of a number, is no
  `Box`.
- A `Ptr` is your word that what it points at is what C++ takes, and passes
  whatever its element type, as in a `ccall`. For an object held inside another,
  `RepliBuild.memberptr(x, :name)` gives the right one
  ([Members of an object](@ref)).
- Where the wrapper cannot tell, because a base of the class is described
  nowhere in the library, the object passes.

Anything else is a `MethodError`, before any C++ runs: a bare struct where the
object goes, a Julia function where a function pointer goes, a
`Vector{Float64}` for a `const int*`, a `Ref{String}` where a `const std::string&`
goes. (A `std::vector` parameter takes a Julia vector: see
[std::vector](@ref "std::vector").)

A string passed for a `const char*` must not contain a zero byte; one that
does is an `ArgumentError`. A `std::string` parameter has no such limit. A
`char*` without `const` takes no string at all ([Strings](#Strings)).

A `noexcept` function is called directly and is less strict about what it
converts: pass it a `Ptr`, a `Ref`, an array, or the class's own `Managed`
object.

A wrapper written by an older RepliBuild does not make these checks. Run
`wrap` again.

## Overloads and default arguments

C++ overloads of one name are one Julia function with several methods. Julia
picks the method from your argument types, so where two overloads differ you
must pass the right type:

- an overload taking `const char*` takes a `String`; one taking `const void*`
  at the same position takes a pointer;
- where one overload takes `const char*` and another `std::string` at the
  same position, a `String` goes to the `std::string` one, which takes all
  of it, zero bytes included. To call the `const char*` one, pass a
  `Cstring` or a byte vector that ends in a zero byte (below);
- where one overload takes `const std::string&` and another `std::string&` at
  the same position, a Julia `String` goes to the first, and a string made with
  `std_string` or a `CppString` to the second, which may change it. C++ chooses
  the same way between a temporary and a string you hold. A `Ref` of a Julia string
  goes to the second too. A `Ptr{Cvoid}` to a string goes to the first;
- an overload taking an enum takes the enum value, not an integer;
- overloads that differ in integer width take that exact type (`Int32(1)` or
  `Int64(1)`);
- a `uint8_t`, `unsigned char` or other fixed-width integer beside an overload that
  takes an integer, a `bool` or an enum takes its exact type: with `f(uint8_t)`
  and `f(int)`, `f(0x05)` calls the first and `f(5)` the second;
- where one overload takes a `double` or a `float` and another an integer, an
  integer goes to the second and any other real number (`1.5`, `1.5f0`, `3//2`,
  `pi`) to the first. Beside a `bool` the first takes the same, `true` and
  `false` go to the second, and `f(1)` is a `MethodError`: it is ambiguous in
  C++ too;
- where one overload takes a `float` and another a `double` or a `long double`,
  each takes exactly its own type: `f(1.5f0)` and `f(1.5)`. `f(1)` calls
  neither, as in C++;
- where one overload takes a `double` and another an enum, an integer never goes
  to the `double` one: `f(1)` means the enumerator with that value, or is a
  `MethodError` where the enum one takes only the enum value (above). Pass the
  `double` one a `Float64`.

An argument that fits no overload is a `MethodError`. It is never a call to
the wrong overload.

With jsoncpp, whose `Json::Value` has constructors taking `const char*`,
`const std::string&` and an enum, among others:

```julia
J.Json_Value_Value(p, "text")      # Value(const std::string&)
s = "text"
GC.@preserve s J.Json_Value_Value(p, Base.unsafe_convert(Cstring, s))   # Value(const char*)
J.Json_Value_Value(p, J.stringValue)                                    # Value(ValueType)
```

Where the two differ in another argument too (`f(const char*, int)` beside
`f(const std::string&, double)`), that argument decides: `f("x", 1)` calls
the first and `f("x", 1.5)` the second. Where the `std::string` overload
belongs to a function that keeps the string it is given, a `String` there is
an `ArgumentError` that says to pass a string made with `std_string`
([A string the function keeps](@ref)).

Some classes declare a method twice, once for an object that is `const` and
once for one that is not (`Cell& at(int)` beside `const Cell& at(int) const`).
The two are one Julia method, and it calls the one that is not `const`, as C++
does for an object you can change. Where that one adds a missing entry, the
call from Julia adds it too. The `const` one is called where it is the one
that gives you a value (a number, a `String`, a vector) and the other only an
address. To have both, give the `const` one a name of your own:

```toml
[wrap.rename]
"_ZNK2tw5Table2atEi" = "tw_Table_at_const"   # its symbol, from the wrapper's function list
```

A class may also have a member function and a static function of one name
(`int size()` beside `static int size(Kind)`). Both are methods of one Julia
function: pass the object to call the member, and what the static function
takes to call that one.

```julia
ms_Field_size(field)       # the member: this object's size
ms_Field_size(kDouble)     # the static function
```

Where the static function takes a pointer to the class itself, or a `void*`,
nothing tells its argument from an object. There is then one method, and
`wrap` names the function that is not reachable.

An untyped pointer (`Ptr{Cvoid}`, such as memory from `Libc.malloc` holding
an object you constructed) at the object's position always goes to the member
function. Where the static function takes a `std::string` there, it takes a
`String` or a `CppString` at that position, and not a raw pointer.

Where two overloads take objects of different C++ types that Julia holds the
same way (two containers the wrapper does not convert), Julia cannot tell which one an
argument is for. Neither is called: the method raises an error naming both,
and `wrap` lists them. Give one a name of its own to call each:

```toml
[wrap.rename]
"_ZN2od8count_ofERKSt3map*" = "od_count_of_object"   # the map overload's symbol
```

A function with default arguments has a shorter method for each argument you
may leave out, with the values C++ would use:

```julia
shapes_Rect_scale(r)          # void scale(double f = 2.0)
shapes_Rect_scale(r, 0.5)
```

This needs [`-fstandalone-debug`](toml.md#Types-declared-only-in-headers), and
covers constructors and member functions.

## Standard library types

`std::string`, `std::vector`, `std::array`, maps and sets, `std::function` and
the other standard types, and the members and elements of a live object, have
a page of their own: [C++ standard library types](std-types.md).


## Implement a class's virtual functions

Some libraries call you back through an object: you derive from their class,
define its virtual functions, and hand the object over. From Julia, give the
functions to the class's owning type, by their C++ names:

```cpp
class Listener {
public:
    virtual ~Listener() {}
    virtual void onValue(int v) = 0;
    virtual std::string onText(const std::string& s) { return "base:" + s; }
};
int fire(Listener& l, int v);
void keep(Listener* l);
```

```julia
l = M.ManagedListener(onValue = v -> println("got ", v))
M.fire(l, 5)                          # got 5
M.text(l, "x")                        # "base:x": a function you do not give keeps the class's own version
```

The object passes wherever C++ takes a pointer or a reference to the class or
to one of its bases. The type's docstring lists the functions you can give.
When exactly one function has to be given, a `do` block gives it, and
constructor arguments come first:

```julia
j = M.ManagedJob("nightly", 3) do i   # Job(const std::string& name, int step), int doStep(int)
    i * i
end
```

Your functions are given what a [`std::function`](@ref "std::function") would
give them: numbers, a `String` for a `std::string`, an enum as its integer, and
a pointer for an object (`Ptr{M.Data}` for a `const Data&`: read it with
`unsafe_load`, or pass it to the class's functions). When the class has several
functions of one name, your function implements each one it has a method for:

```julia
scale(v::Int32) = v + 100             # implements scale(int); scale(double) stays the class's own
t = M.ManagedTracked(scale = scale)
```

A `va_list` (`virtual void Logv(const char* format, std::va_list ap)`) arrives as a
pointer. Its values can be read only by something that knows their types, so give it,
once, to the C library with the format it came with:

```julia
function logv(format, ap)
    buf = zeros(UInt8, 4096)                   # a longer message is cut
    @ccall vsnprintf(buf::Ptr{UInt8}, length(buf)::Csize_t, format::Cstring, ap::Ptr{Cvoid})::Cint
    println(GC.@preserve buf unsafe_string(pointer(buf)))
end
logger = M.ManagedLogger(Logv = logv)
```

A function can use the class's own version of itself. It has the name of the
class's function with `_base` at the end (not exported, and there is none for a
pure virtual function):

```julia
l = M.ManagedListener(onValue = v -> nothing,
                      onText = s -> M.vo_Listener_onText_base(l, s) * "!")
M.text(l, "x")                        # "base:x!"
```

### Give it to a smart pointer

Many libraries take the object as a `std::shared_ptr` or a `std::unique_ptr`.
Pass the object itself where one is taken by value. The library owns it from
then on, and Julia's object can no longer be used:

```julia
M.keep_shared(M.ManagedListener(onValue = record))     # void keep_shared(std::shared_ptr<Listener>)
M.keep_unique(M.ManagedListener(onValue = record))     # void keep_unique(std::unique_ptr<Listener>)
```

To give one object to several functions, or to one that takes a
`const std::shared_ptr<Listener>&`, make the `std::shared_ptr` yourself with
`RepliBuild.shared`, and pass that:

```julia
s = RepliBuild.shared(M.ManagedListener(onValue = record))
M.keep_shared(s)
M.keep_shared_ref(s)
M.fire(RepliBuild.pointee(s), 2)      # the object it points at
```

The object is deleted when its last owner lets go, on whatever thread that
happens, and your functions stay alive until then. When the library takes
smart pointers to more than one of the object's classes, name the one you want:
`RepliBuild.shared(x, M.Listener)`.

### How long it lives

Keep the object for as long as the library may use it. Julia deletes it when it
collects it, or when you call `RepliBuild.release!(l)`:

```julia
const listener = M.ManagedListener(onValue = record)
M.keep(listener)                      # void keep(Listener*): stored
```

For a function that takes ownership (the library deletes the object itself),
pass `RepliBuild.disown!(l)` instead of `l`. Your functions stay alive until C++
deletes the object, whoever does it. Using the object afterwards is an error.

### Errors and threads

An error in your function comes out of the wrapper call that was running, as
the error it was, just as for a [function the library calls](@ref "Errors in your function").
Where C++ cannot throw (a function declared `noexcept`, a thread of the
library's), C++ is given a zero and the running call throws the error when it
returns. With no call running it is printed. A pure virtual function you did not
give is such an error, and names the function.

The library may call your functions from its own threads, during your call or
later. Where a function or a destructor waits for such a thread, name it in
`[wrap] blocking` ([Functions that wait](@ref)).

Your function must not throw when the library calls it from inside a `noexcept`
function that was not given the object: that ends the process, as in C++.

### What cannot be implemented

`wrap` lists the classes Julia can implement, and the ones it cannot with the
reason: a `final` class, one without a constructor a subclass may call, or one
with a function that must be given and that takes or returns a class by value.
A class that is missing from both lists is not described by the library's debug
information: add `-fstandalone-debug` to `[compile] flags`.

## Standard types passed by value

When a function takes or returns one of these by value, the wrapper has a
struct for it:

| C++ | Julia |
|:----|:------|
| `std::pair<double, double>` | `pair_double_double`, with fields `first` and `second`; a parameter takes a `Pair` ([std::pair and std::tuple](@ref "std::pair and std::tuple")) |
| `std::array<double, 2>` | A tuple, `NTuple{2, Float64}`, both ways; the struct `array_double_2UL` is returned by `<name>_struct` ([std::array](@ref "std::array")) |
| `std::tuple<…>` | A struct of its contents; a parameter takes a tuple |
| `std::complex<double>` | `complex_double`; a parameter takes a `ComplexF64` ([std::complex](@ref "std::complex")) |
| `std::string_view` | A `String`, both ways ([std::string_view](@ref "std::string_view")) |

```julia
r = M.minmax_pair(3.0, 1.5)           # std::pair<double, double>
(r.first, r.second)                   # (1.5, 3.0)
```

A library class with a destructor is returned as the object itself
([Objects returned by value](@ref)). Any other class returned by value comes
back as a Julia struct holding its bytes.

## Exceptions

A C++ exception becomes a Julia exception carrying the C++ message. That
includes one thrown by an `extern "C"` function of a C++ library:

```julia
try
    shapes_checked_sqrt(-1.0)
catch e
    e isa RepliBuild.JITManager.CxxException      # true
    e.message                                      # "negative input": what()
    e.type                                         # "std::domain_error": the class that was thrown
    showerror(stdout, e)                           # C++ exception: std::domain_error: negative input
end
```

Many libraries keep the useful part of an error in the exception object: an
error code, a position in a file, a fuller text. `RepliBuild.exception_object(e,
T)` is that object as one of the wrapper's classes, what `catch (const T& x)`
gives in C++:

```julia
try
    F.parse_int("zz")
catch e
    x = RepliBuild.exception_object(e, F.Exception)   # nothing when it is no F.Exception
    x === nothing && rethrow()
    F.Exception_displayText(x)                        # the library's own methods, on the thrown object
    F.Exception_code(x)
    x.line                                            # a member
end
```

`T` is the class that was thrown or a base of it. The object passes wherever
C++ takes a pointer or a reference to one. It stays alive for as long as `e` or
`x` does; `RepliBuild.release!(e)` lets go of it at once, and using it after
that is an error. A pointer one of its methods returns (a nested exception, for
example) is valid only while it is alive.

Something thrown that is no `std::exception` arrives too. `e.type` names it
(`"int"` for `throw 42`), and `e.message` says it has no `what()`.

`exception_object` knows the classes of the library that derive from
`std::exception`, those its own code throws, and their bases, where a header
declares them. For any other type it is an `ArgumentError` that says why.
`std::runtime_error` and the other standard classes are not the library's:
`e.type` and `e.message` are what there is of one. A package built by an older
RepliBuild has `e.type` and `e.message` at once, and `exception_object` after
`build` and `wrap` are run again.

An exception thrown by a C++ `std::function` you call from Julia
([std::function](@ref "std::function")) has its message alone: `e.type` is `""`.

## Inheritance

Pass a pointer to a derived object wherever a base-class method wants its
object. That works as is for ordinary single inheritance.

A virtual method runs the override of the class the pointer really points at:
`Animal_legs(p)` on a `Dog` runs `Dog::legs`. That includes a pure virtual
method: `Animal_name(p)` works although `Animal` itself has no body for
`name()`. An abstract class cannot be constructed: `Animal_Animal(p, 4)`
raises an error, as C++ refuses `Animal a(4);`. Construct a class that defines
the method, take the object from the library, or
[implement the class in Julia](@ref "Implement a class's virtual functions").

With multiple or virtual inheritance a base class may not start at the
beginning of the object. For those the wrapper defines
`<Derived>_as_<Base>(p)`. Call the base's methods on its result:

```julia
b = Derived_as_Base2(d)
Base2_method(b)
```

`Derived_as_Base2` takes the derived object in any form you hold it: a
`Ptr`, a `Ref`, an object a function returned by value, a `Managed` object, a
factory object, a smart pointer to one. It returns a `Ptr{Base2}` into that
object, so keep the object alive while you use the pointer:

```julia
it = make_item(3)                          # returned by value: held by Julia
GC.@preserve it count_of(Item_as_Counted(it))
```

If the wrapper has such a function for a pair of classes, use it for a
method's object. If it has none, pass the pointer directly. A function that
takes a reference to the base (`const Base2&`) takes the derived object
itself and finds the base's part, except for a virtual base
([What a pointer argument accepts](@ref)).

## Small objects returned by value

Some libraries return small handle objects by value (pugixml's `xml_node`).
Methods want a pointer to them. A helper does the conversion:

```julia
withptr(f, h) = (r = Ref(h); GC.@preserve r f(Base.unsafe_convert(Ptr{typeof(h)}, r)))

name = withptr(node -> pugi_xml_node_name(node), root)
```

## Types declared inside a class

A type declared inside a C++ class has two names in the wrapper, its own and
one with the class in front: `ClosestRayResultCallback` and
`btCollisionWorld_ClosestRayResultCallback`. They are the same type.

The values of an unnamed `enum { … }` declared inside a class are constants
with the class in front, as C++ writes `Directory::kMaxDepth`:
`class Directory { enum { kMaxDepth = 64 }; … }` gives `Directory_kMaxDepth`,
which is `64`, and `kMaxDepth` as well. When two classes give one name
different values, only the names with the class in front are there
(`Directory_kLimit`, `Pad_kLimit`).

## Two types with one name

Two classes can each declare a type of the same name:

```cpp
namespace sn {
class Directory {
public:
    class Context { /* ... */ };
    enum Status { kOpen = 1, kClosed = 2 };
};
class Pad {
public:
    class Context { /* ... */ };
    enum Status { kDrawn = 16, kHidden = 32, kFrozen = 64 };
};
Directory::Context dir_context(Directory* d);
int depth_of(const Directory::Context& c);
int status_code(Directory::Status s);
}
```

Each is a type of its own, named like a function, with its namespace and class
in front: `sn_Directory_Context` and `sn_Pad_Context`, `sn_Directory_Status`
and `sn_Pad_Status`. Each is returned and passed like any other, and each enum
has all its values:

```julia
d = sn_directory_new(7)
c = sn_dir_context(d)          # an sn_Directory_Context
sn_depth_of(Ref(c))            # 70
sn_status_code(kClosed)        # 102
```

`Context` alone still works: it names the type wrappers made before this
change gave that name (here `sn_Pad_Context`; `Context === sn_Pad_Context`).
Write the full names in new code. A value's short name stays with the enum
that had it before (`kNone` is `Pad::Mode`'s), and the same name in the other
enum is written with its enum in front (`sn_Directory_Mode_kNone`).

Two types of one name that nothing else tells apart cannot be passed by
value: two C files that each define a `struct state`, or two C++ files that
each define one in an unnamed namespace. A function that takes or returns one
says so when called; keep it out with `[wrap] exclude_symbols`.

A wrapper gets this when its library is built again
([After you update RepliBuild](support.md#After-you-update-RepliBuild)).

---

# A CMake project's module

A [CMake project](graph.md) is one module with a submodule per library. Call
each library through its submodule. A type that several libraries share is
one type, so values pass between them:

```julia
include("julia/HelloWorld.jl")
H, W = HelloWorld.Hello, HelloWorld.World

W.Vec2 === H.Vec2                                        # true
W.hw_travel(H.hw_vec2(0f0, 0f0), H.hw_vec2(3f0, 4f0))    # 5.0f0
```

Load the top module, never one library's file by itself.
