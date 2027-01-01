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
- A `char*` result is copied into a `String`. A NULL result is `nothing`.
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

## std::string

- A function returning `std::string` returns a Julia `String`.
- A function returning `const std::string&` returns a Julia `String` too
  ([A string the library keeps](@ref)).
- A parameter declared `std::string` or `const std::string&` takes a Julia
  `String`.
- A parameter declared `std::string&`, which the function writes, takes a `Ref` of a
  string ([A string the function writes](@ref)).
- A parameter declared `std::string_view` takes a Julia `String`
  ([std::string_view](@ref "std::string_view")).
- `std::wstring`, `std::u16string`, `std::filesystem::path` and the like take and return
  a Julia `String` too ([Paths, wide strings and other text](@ref)).

No TOML entry is needed for any of these. Functions returning a string carry
a suffix on Linux: `shapes_Shape_name_abi_cxx11`. Rename them if you like.

A string type with its own allocator
(`std::basic_string<char, std::char_traits<char>, MyAllocator<char>>`) takes
and returns a Julia `String` the same way. The library's allocator makes and
frees the C++ string.

Where the C++ runtime exports no constructor to build a string with (libc++,
which the Windows toolchain uses), the build compiles one into your library,
and the parameter takes a Julia `String` the same way. A library built by an
earlier RepliBuild gets this on a rebuild, not on a re-wrap.

A Julia `String` passed to a `std::string` parameter becomes a C++ string for
the length of the call, and is freed when the call returns. That is right for
a function that reads the string during the call, which is most of them. It is
also right for one that returns its argument, or characters of it, as a
`const std::string&`, a `std::string_view` or a `const char*`: the wrapper copies
the result into a Julia `String` before anything is freed. The same holds for a
container a function returns by `const&` and for a `std::span` over one.

What a wrapper hands back as an address or a view is not copied: the
`<name>_ptr` and `<name>_struct` forms of such a function, a `const int&` into a
vector, a `std::map<K, V>&` or a pointer to one. If it may point into an argument, pass a C++
object that lasts (for a string, `std_string`, below) and keep it while you
use the result.

### A string the function writes

A `std::string&` that is not `const` is a string the function may change. A Julia
`String` cannot be changed, so put it in a `Ref`, and read the `Ref` after the call:

```julia
r = Ref("abc")
M.tp_append(r, "def")                    # void append(std::string& s, const char* t)
r[]                                      # "abcdef"
```

- The text is copied into a C++ string, and what the function left there is copied back
  once the call has returned. A call that throws leaves the `Ref` as it was.
- A bare `String` there is an `ArgumentError` that says this: what the function wrote
  would be lost. One `Ref` at two such parameters of one call is an error too.
- For a string several calls change in turn, make one that lasts with `std_string`
  (below) and pass that. It is the C++ string itself, and nothing is copied. A pointer to
  a string the library owns passes the same way.
- **A constructor takes no `Ref` there**, and says so: the object usually keeps the
  reference and writes to it later. Pass a string made with `std_string`, and keep it. The
  same goes for any other function that keeps the reference, which the wrapper cannot see.
- A `std::wstring&` and a `std::filesystem::path&` take a `Ref` of a string the same way.

A wrapper made by an earlier RepliBuild gets this for `std::string&` on a re-wrap.

### A string the function keeps

Some functions keep a reference to the string they are given: a view, a
parser, a tokenizer that remembers where the text is. C++ libraries mark these
by declaring a second overload, for a temporary, as deleted:

```cpp
void hold(const std::string& s) noexcept { p_ = s.data(); n_ = s.size(); }
void hold(const std::string&& s) = delete;   // a temporary would dangle
```

Where a class declares such a deleted overload, the wrapper does not take a
Julia `String` there. It throws an `ArgumentError` that says so, because the
C++ string it would build is freed when the call returns, and what the
function kept would then point at freed memory. Make a string that lasts with
the module's `std_string`, keep it for as long as the object uses it, and pass
that:

```julia
k = Ref(M.Keep())
GC.@preserve k M.sk_Keep_hold(Base.unsafe_convert(Ptr{M.Keep}, k), "text")
# ERROR: ArgumentError: sk_Keep_hold keeps a reference to the std::string it is given …

s = M.std_string("text")                  # a C++ std::string, made from Julia text
GC.@preserve k M.sk_Keep_hold(Base.unsafe_convert(Ptr{M.Keep}, k), s)
# k now holds the characters of `s`, for as long as `s` lives
```

What `std_string` returns:

- It is a C++ `std::string` that lasts until Julia collects it, or until
  `RepliBuild.release!(s)` frees it. After `release!`, using it is an error.
- It is passed as the object itself where a `std::string` is taken by
  `const&` or by `&`, and is never copied or freed by the call. A function
  that changes it (`void append(std::string& s, …)`) changes `s`, and you
  read the change back. `s[] = "text"` and `append!(s, "text")` change it from Julia.
- Where a `std::string` is taken by value it is copied, as C++ copies a
  string there: the function gets its own copy, and `s` is left as it was.
- It is a Julia `AbstractString`: `String(s)`, `s == "text"`, `length(s)` and
  iteration read the C++ string's current characters. Where a function takes
  `const char*`, a copy of its characters is passed.
- It exists in every module with a function that takes a `std::string`. It is
  not exported: call it as `M.std_string`. A string type with its own
  allocator gets its own maker, `M.std_string_<type name>`.

A library's own view of characters needs no such overload: its constructors and its
assignment always take a string that lasts ([A library's own view](@ref)).

For any other class only the deleted overload is read. A function that keeps the string and has
no deleted overload (simdjson's `padded_string_view(const std::string&)`)
still takes a Julia `String`, and keeps freed memory: pass a `std_string` to
such a function yourself. A free function's deleted overload is invisible to
the wrapper too, since the compiler records nothing for it. A library whose
`[compile] flags` ask for `-gdwarf-4` gives no sign either. A wrapper made by
an earlier RepliBuild gets both the refusal and `std_string` on a re-wrap.

### A string the library keeps

A function returning `const std::string&` hands out a string the library still
owns. The wrapper reads it into a Julia `String`:

```julia
n = M.txt_shared_named()                 # Named& shared_named()
M.txt_Named_name_abi_cxx11(n)            # "the shared one"   (const std::string& Named::name() const)
M.txt_Named_rename(n, "another")         # void Named::rename(const std::string&)
M.txt_Named_name_abi_cxx11(n)            # "another"
```

- The `String` is a copy, made when you call. A later change in the library
  does not reach it, so call again to read the new text.
- The same name with `_ptr` returns the address of the library's own string,
  which you can pass wherever a `std::string` is taken:
  `M.txt_Named_name_abi_cxx11_ptr(n)`.
- A reference that is not `const` (`std::string&`) and a pointer
  (`const std::string*`) still come back as an address.

A wrapper made by an earlier RepliBuild gets this on a re-wrap. Code that
used the address such a function returned now gets a `String`: use the `_ptr`
name where you need the address.

### std::string_view

A parameter declared `std::string_view`, by value or by `const&`, takes a
Julia `String`:

```julia
M.txt_view_length("hello")               # 5   (size_t view_length(std::string_view))
M.txt_view_length("a\0b\0c")             # 5: a view has a length, so a NUL is a character
M.txt_view_count("banana", Int('a'))     # 3   (int view_count(const std::string_view&, char))
```

- Nothing is copied. The view points at the Julia string for the length of
  the call. A function that keeps the view and reads it later reads memory
  Julia may have freed, as with a `const char*`.
- A library's own view type works the same way when it is built from a
  pointer and a length, is read by `data()` and `size()`, and is plain data.
  Its own functions are in [A library's own view](@ref).
- Where C++ has both `f(const char*)` and `f(std::string_view)`, a Julia
  `String` goes to the `const char*`, as it always did. The same holds
  beside `f(const std::string&)`. The view then takes only its own struct.
  Where another argument tells the two apart (`f(std::string_view, int)`
  beside `f(const char*, double)`), the string goes to the one the other
  arguments fit.
- Overloads that take the same view and differ elsewhere each take a
  `String` there: `parse("a = 1", "file.toml")` calls
  `parse(std::string_view, std::string_view)` beside
  `parse(std::string_view, std::string&&)`.
- The view's own struct still goes there, as before.

A `std::string_view` a function **returns**, by value or by `const&`, comes back as
a `String`:

```julia
M.tvb_word(7)                            # "word"          (std::string_view word(int))
M.tvb_kept()                             # "kept"          (const std::string_view& kept())
M.tvb_trimmed("  padded ")               # "padded"        (std::string_view trimmed(std::string_view))
M.tvb_word_struct(7)                     # the view itself: a pointer and a length
```

- The `String` is a copy, so what the library does with its characters later does
  not reach it. Every byte is kept, a NUL among them, and a view of nothing is `""`.
- `<name>_struct` returns the view itself, as `<name>` did before, and `<name>_ptr` the
  address of one returned by `const&`. Pass it on where a view is taken, for as long as the
  library keeps the characters: a view of a Julia string you passed to that same call is
  over memory that is gone. Neither is there where the library has a function of that name.
- An object that holds a view reads it as a `String` too: `RepliBuild.member(x, :payload)`
  ([Members of an object](@ref)).
- Still a pointer and a length: a view inside a `std::set`, a `std::map` or a
  `std::optional`, a view in a struct you copied out of C++, a wide view a function returns
  (`std::wstring_view`), and one C++ passes to your own function. Read such a one by hand
  while the call that gave it to you runs.
- Not text: `std::span<const char>`, which is a vector of bytes.

#### A library's own view

Where a function takes a library's own view (leveldb's `Slice`), pass the Julia string
itself. To hold a view as an object, make one from a string that lasts:

```julia
M.ov_length("text")                      # 4   (size_t length(const Slice&)): no Slice to make

s = M.std_string("alpha beta")           # keep s for as long as v is used
v = Ref(M.Slice())
M.ov_Slice_Slice(v, s)                   # Slice(const std::string&)
M.ov_Slice_data(v)                       # "alpha beta"
M.ov_Slice_remove_prefix(v, 6)
M.ov_Slice_data(v)                       # "beta"
```

- A view keeps the address of what it is made from. Its constructors, `operator=`,
  `assign`, `set` and `reset` do not take a Julia `String` where C++ takes a
  `const std::string&`: the C++ string made from it would be gone when the call returns.
  That is an `ArgumentError` naming the function that makes one that lasts.
- Made from a `const char*`, with or without a length, a view points at the Julia
  `String` you pass. Keep that string (`GC.@preserve`). A `SubString` would be passed as a
  copy, and is an `ArgumentError`: pass `String(x)`.
- `data()`, `begin()` and `c_str()` give the view's own characters, as many as its
  `size()`, with a NUL among them kept; `end()` is `""`. The addresses are under
  `<name>_ptr`. Any other function of the view that returns a `const char*` is read up to a
  NUL.

A `std::vector<std::string_view>` takes a vector of Julia strings, and one a function
returns is a `Vector{String}`. So do a `std::span<const std::string_view>` and a
`std::initializer_list<std::string_view>`, and a vector of such vectors:

```julia
M.tp_total(["ab", "cde"])                # 5   (int total(const std::vector<std::string_view>&))
M.tp_words("a few words")                # ["a", "few", "words"]   (std::vector<std::string_view> words(const std::string&))
```

- The characters are not copied on the way in: each view points at a Julia string for the
  length of the call. **A function that keeps the vector, or one of its views, keeps
  addresses Julia may free**, as with a single `std::string_view`, and nothing tells the
  wrapper that it does.
- What comes back is copied, while the arguments of the call still exist.
- Beside an overload taking `std::vector<std::string>`, a vector of strings goes to that
  one, as it did.
- A `std::vector<std::string_view>&` the function fills takes no Julia strings.

A library built by an earlier RepliBuild gets this on a rebuild, not on a
re-wrap.

### Paths, wide strings and other text

These take a Julia `String` by value and by `const&`, and come back as one:

| C++ | Encoded as |
|:----|:-----------|
| `std::filesystem::path` | bytes, as they are |
| `std::u8string` | UTF-8 |
| `std::u16string` | UTF-16 |
| `std::u32string`, and `std::wstring` on Linux | UTF-32 |

```julia
M.tp_path_join("a dir", "é.txt")         # "a dir/é.txt"   (path path_join(const path&, const path&))
M.tp_wtwice("€😀")                       # "€😀€😀"        (std::wstring wtwice(std::wstring))
r = Ref("a/b/c"); M.tp_path_up(r); r[]   # "a/b"           (void path_up(path&))
```

- The text is converted by Julia's `transcode`, from UTF-8 and back. A string that is not
  valid UTF-8 has no UTF-16 or UTF-32 form, and is an `InvalidCharError` before any C++
  runs. A lone surrogate passes both ways, as `transcode` passes it. A path and a
  `std::u8string` take any bytes. A zero byte is a character like any other.
- `<name>_held` returns the C++ object itself, for a function you pass it on to, and
  `<name>_ptr` the address of one returned by `const&`. `String(x)` reads the text of such
  an object.
- **One that lasts**, for a function that keeps what it is given, comes from the module:
  `M.std_filesystem_path("a/b")`, `M.std_wstring("text")`, `M.std_u8string`,
  `M.std_u16string`, `M.std_u32string`. Keep it for as long as the library uses it. They are
  not exported.
- A `std::wstring_view` parameter, and the views of the other kinds, take a `String` for
  the length of the call.
- **A string class of the library's own** works at a parameter too: a class that owns its
  characters, is built from a pointer and a length, and is read by `data()` and `size()`.
  `M.make_Label("text")` makes one that lasts. One a function returns stays the object it
  is, with the library's own functions to read it, and `String(x)` copies its text out.
- Where C++ has an overload that takes a narrow string (`f(const std::string&)` or
  `f(const char*)` beside `f(const std::wstring&)` or `f(const std::filesystem::path&)`), a
  `String` goes to that one, as it did. So does one beside `f(std::istream&)`. Pass a string
  the module made (`M.std_filesystem_path("a/b")`) to reach the other. Two such types beside
  each other (`f(const std::wstring&)`, `f(const std::u16string&)`) take none, since C++
  would not choose either.
- `const wchar_t*` is not converted.

A library built by an earlier RepliBuild gets this on a rebuild. A function that returned
the C++ object now returns its text: use the `_held` name where you pass the object on.

### std::ostream and std::istream

A function that prints into a `std::ostream&` takes any Julia `IO`: an
`IOBuffer`, an open file, a pipe, `stdout`. A function that reads from a
`std::istream&` takes an `IO`, a `String` or a byte vector. The examples are
from a library with a `Point`:

```julia
io = IOBuffer()
M.st_print_point(io, 3, 4)               # int print_point(std::ostream&, int, int)
String(take!(io))                        # "(3, 4)"

M.st_count_bytes("hello")                # 5   (long count_bytes(std::istream&))
M.st_count_bytes(UInt8[1, 0, 255])       # 3: any byte is data, zero included
open(M.st_count_bytes, "data.txt")       # a file, from where it is to its end
```

Nothing goes into the TOML for this.

- **Output appears when the call returns.** The function writes into memory,
  and what it wrote goes to your `IO` in one piece after the call. If the call
  throws, nothing is written. A function that prints progress over a long run
  shows it all at the end.
- **An input `IO` is read to its end before the call**, however little the
  function reads. Afterwards the `IO` is at its end. A terminal or a socket
  that never ends makes the call wait. To let several calls read on from one
  another, make the stream yourself (below).
- A function that returns the stream it was given (`operator<<` does) returns
  your `IO`, so calls can be chained:
  `M.st_operatorlessless(M.st_operatorlessless(io, a), b)`.
- Where C++ has an overload that takes text (`parse(std::string_view)` beside
  `parse(std::istream&)`), a `String` and a byte vector go to that one, as
  they did, and an `IO` goes to the stream.
- A function that takes the string stream itself (`std::ostringstream&`,
  `std::istringstream&`) takes an `IO` the same way. Where another overload
  takes the `IO` already, or could, as `f(std::ostream&)` does beside
  `f(std::ostringstream&)`, it goes to that one alone.
- Where C++ has one overload that reads and one that writes
  (`f(std::istream&)` beside `f(std::ostream&)`), an `IO` could be either, and
  the call is a `MethodError` that says it is ambiguous. Pass a stream made as
  below, which says which.
- A pointer (`std::ostream*`), a wide stream (`std::wostream&`), a
  `std::ofstream&` and a library's own stream class take no `IO`.

#### A stream the function keeps

Some objects keep the stream they are given and use it later: a logger's sink,
an emitter, a tokenizer. The stream made for an `IO` ends with the call, so such
an object would be left with a stream that no longer exists.

**A constructor takes no `IO`.** Most that take a stream keep it, so an `IO`
there is an `ArgumentError` (for an input stream, a string or bytes too),
whether you call the constructor itself or `ManagedKeeper(io)`. Make a stream
that lasts, and keep it for as long as the object uses it:

```julia
s = M.std_ostringstream()
k = M.ManagedKeeper(s)                   # Keeper(std::ostream&) keeps it
M.st_Keeper_say(k, 1)
String(take!(s))                         # "say 1;"   what was written since the last take!

i = M.std_istringstream("10 20 30")      # a string or bytes
r = M.ManagedReader(i)                   # Reader(std::istream&) reads on from it
M.st_Reader_next(r), M.st_Reader_next(r) # (10, 20)
```

- **Any other function that keeps the stream needs one of these too**
  (`logger.set_output(std::ostream&)`, a `make_writer(std::ostream&)`).
  RepliBuild cannot tell from the declaration that it does, takes your `IO`,
  and the library then uses freed memory.
- Both exist in every module with a function that takes a `std::ostream&` or a
  `std::istream&`, or a string stream. They are not exported: call them as `M.std_ostringstream`.
- Each is freed when Julia collects it, or at once with
  `RepliBuild.release!(s)`, after which using it is an `ArgumentError`.
- They also pass where a function takes the string stream itself, by
  reference or by pointer (`const std::ostringstream&`, `std::istringstream*`),
  and where it takes a pointer to a stream (`std::ostream*`). A
  `const std::ostringstream&` takes no `IO`: the function reads what was
  written to it.

A library built by an earlier RepliBuild gets all of this on a rebuild, not on
a re-wrap.

### A string inside a struct

A struct member declared `std::string` reads as a `String` when you read it
from the C++ object itself. An object a function returned by value is held by
Julia ([Objects returned by value](@ref)), and its members read as fields:

```julia
p = M.ppl_make_person(1, "ann", 2.0)   # Person make_person(int, const char*, double)
p.name                                 # "ann"   (struct Person { int id; std::string name; double score; })
p.id                                   # 1
```

For an object the library owns, which you have a pointer to, and for a struct
inside a struct, use `RepliBuild.member`. `RepliBuild.member(x, :a, :b)` is
C++'s `x.a.b`:

```julia
q = M.ppl_first_person()               # const Person* first_person()
RepliBuild.member(q, :name)            # "the first person, with a name longer than the short buffer"
RepliBuild.member(q, :id)              # 7

t = M.ppl_make_tagged("lbl", 2, "bob", "a note")    # struct Tagged { std::string label; Person owner; std::string note; }
t.label                                # "lbl"
RepliBuild.member(t, :owner, :name)    # "bob"
```

Each read copies the string as it is at that moment, so read again after the
library changed it. A string with its own allocator reads the same way.

A struct you **copied** out of C++ (`unsafe_load(q)`, or `t.owner`) holds the
string's bytes, which only C++ can read. Read the string from the object or
the pointer, as above. An array of strings and a pointer to a string are not
read as text either. A wide string and a path are, after a rebuild.

`RepliBuild.setmember!(q, :name, "new")` writes one: [Members of an object](@ref)
has that, and every other kind of member.

## std::vector

- A parameter declared `std::vector<T>`, `const std::vector<T>&` or
  `std::vector<T>&&` takes a Julia vector.
- A parameter declared `std::vector<T>&`, which the function fills or
  changes, takes a Julia `Vector`, and what the function left there is in it
  when the call returns.
- A function returning `std::vector<T>` or `const std::vector<T>&` returns a
  Julia `Vector`.

No TOML entry is needed. `T` is plain data: a number, an enum, a pointer, or a
struct of the library that is plain data. It can also be another vector of
those, or a `std::string`:

| C++ | Julia |
|:----|:------|
| `std::vector<int>` | `Vector{Int32}` |
| `std::vector<double>` | `Vector{Float64}` |
| `std::vector<Pt>` (a library struct) | `Vector{Pt}` |
| `std::vector<std::vector<Pt>>` | `Vector{Vector{Pt}}` |
| `std::vector<std::string>` | `Vector{String}` |

```julia
M.vec_sum(Cint[1, 2, 3])                 # 6      (long sum(const std::vector<int>&))
M.vec_sum([1, 2, 3])                     # 6: a Vector{Int} is converted
M.vec_sum(1:100)                         # 5050: any vector will do
M.vec_sum_value([4, 5])                  # 9      (long sum_value(std::vector<int>))

sq = [M.Pt(0, 0), M.Pt(10, 0), M.Pt(10, 10), M.Pt(0, 10)]
M.vec_twice_area(sq)                     # 200    (long twice_area(const std::vector<Pt>&))
M.vec_count_points([sq, sq[1:2]])        # 6      (size_t count_points(const std::vector<std::vector<Pt>>&))
M.vec_total_chars(["ab", "cde"])         # 5      (size_t total_chars(const std::vector<std::string>&))

M.vec_iota(5)                            # Int32[1, 2, 3, 4, 5]        (std::vector<int> iota(int))
M.vec_square(7)                          # 4-element Vector{Pt}        (std::vector<Pt> square(long))
M.vec_grid(2, 1)                         # 2-element Vector{Vector{Pt}}
```

- **The elements are copied, each way.** C++ gets a `std::vector` of its own,
  built from your elements and destroyed when the call returns. What comes
  back is a Julia `Vector` holding a copy; the C++ vector is destroyed once it
  has been read. A change the function makes to a vector it takes by value,
  by `const&` or by `&&` does not reach yours.
- **A vector of another element type is converted first**, element by
  element: `[1, 2, 3]` and `1:3` pass where `std::vector<int>` is taken. An
  element that does not fit is an error before any C++ runs
  (`M.vec_sum([2^40])` is an `InexactError`), as for a number.
- An enum's elements come back as values of the wrapper's enum, and go in as
  those or as integers.
- A `std::vector<std::complex<double>>` takes a `Vector{ComplexF64}`, and one a
  function returns is a `Vector` of the wrapper's struct:
  [std::complex](@ref "std::complex").

### A vector the function fills or changes

A parameter declared `std::vector<T>&`, with no `const`, is one the function
writes. Pass a Julia `Vector`: C++ gets a `std::vector` built from it, and
when the call returns your vector is resized and overwritten with what the
function left.

```julia
v = Cint[9, 9]
M.vec_append(v, 5)                       # void append(std::vector<int>&, int)
v                                        # Int32[9, 9, 5]
M.vec_refill(v, 2)                       # void refill(std::vector<int>&, int): 1..n
v                                        # Int32[1, 2]

paths = Vector{Vector{M.Pt}}()
M.vec_split(sq, paths)                   # void split(const std::vector<Pt>&, std::vector<std::vector<Pt>>&)
length(paths)                            # 4: one path per point

words = ["ab", "cd"]
M.vec_upper(words)                       # void upper(std::vector<std::string>&)
words                                    # ["AB", "CD", "DONE"]
```

- **It is your vector that changes**, the same object, longer or shorter as
  the function left it. So it has to be a `Vector` (or a `Ref` holding one):
  a range or a view cannot be resized, and passing one is an `ArgumentError`
  that says to `collect` it first.
- **A `Vector` of another element type passes.** Its elements are converted
  on the way in, and the result is converted back into the vector's own type:
  `x = [10, 20]; M.vec_append(x, 30)` leaves `x` a `Vector{Int}` holding
  `[10, 20, 30]`. Where a result does not fit that type
  (`M.vec_append(UInt8[1], 300)`), the call raises after C++ ran and the
  vector is left as it was.
- **If the call throws, your vector is as it was**, whatever the function had
  already done to its own.
- **One vector at two parameters the function writes is an `ArgumentError`**,
  raised before anything runs: C++ would see one vector at both, and the
  wrapper would hand it two. The same vector at a parameter the function
  reads and one it writes is fine; the function reads a copy made before the
  call.
- A C++ vector passes there too and is written where it is, with no copy:
  one a `_held` function returned (below), one from `create_std_vector_…()`
  ([Containers](@ref)), or an address the library gave you. A function that
  keeps the vector's address for later needs one of these: the vector built
  from a Julia `Vector` is destroyed when the call returns.

### What is not converted

- A pointer to a vector (`std::vector<T>*`). Make a C++ one with the module's own
  function and pass that ([A container the library keeps](@ref)):

  ```julia
  atoms = M.std_vector_std_string()           # an empty std::vector<std::string>
  M.lib_words(atoms)                          # void words(std::vector<std::string>* out)
  collect(RepliBuild.elements(atoms))         # ["alpha", "beta"]
  ```

`std::vector<bool>` has [a section of its own](@ref "Vectors of bool").

A vector of a class with a destructor or a copy constructor of its own is a
`Vector` of objects: [Maps, sets, lists and optionals](@ref).

`wrap` lists the vector types it found and does not convert, with the reason.

### The C++ vector itself

A function that returns a vector by value also comes with the name plus
`_held`, which returns the C++ object instead of copying it out. Julia holds
it where C++ built it ([Objects returned by value](@ref)), and it passes
wherever the vector type is taken, an out-parameter included:

```julia
h = M.vec_iota_held(4)                   # the std::vector<int> itself
M.vec_append(h, 40)                      # void append(std::vector<int>&, int): writes into h
M.vec_sum(h)                             # 50
```

[`RepliBuild.elements(h)`](@ref "Reading a container where it is") reads its elements
without copying them.

A function that returns `const std::vector<T>&` hands out a vector the library
still owns. The wrapper copies its elements into a Julia `Vector` when you
call; the same name with `_ptr` returns the address of the library's own
vector, which passes wherever the type is taken:

```julia
poly = M.vec_shared_poly()               # Poly& shared_poly()
M.vec_Poly_set(poly, sq)                 # void Poly::set(const std::vector<Pt>&)
M.vec_Poly_points(poly)                  # 4-element Vector{Pt}   (const std::vector<Pt>& Poly::points() const)
M.vec_twice_area(M.vec_Poly_points_ptr(poly))    # 200: the library's own vector, not a copy
```

### Overloads

Where two C++ functions of one name differ only in what their vector holds,
the Julia vector's element type picks one, and it has to match exactly:

```julia
M.vec_kind_of(Cint[1, 2])                # int kind_of(const std::vector<int>&)
M.vec_kind_of([1.0, 2.0])                # int kind_of(const std::vector<double>&)
M.vec_kind_of(Float32[1])                # ERROR: MethodError
M.vec_kind_of([])                        # ERROR: names both functions
```

A vector whose element type could be either's (`Any[]`), and an untyped pointer
(`Ptr{Cvoid}`, `C_NULL`), do not say which function they are for. Neither is
called, and the error names both. Write the element type (`Cint[]`). A C++ vector
that Julia holds, from a `_held` function or made with `std_vector_int([1, 2])`,
goes to the function that takes its type.

Where one overload takes a vector and another a pointer to the same element
type (`f(const std::vector<int>&)` beside `f(const int*)`, or
`f(std::vector<int>&)` beside `f(int*)`), a Julia vector goes to the pointer,
as it did before wrappers converted vectors. Pass a C++ vector to reach the
other.

Where one overload reads a vector and another of the same name writes it
(`int tally(const std::vector<int>&)` beside `int tally(std::vector<int>&)`),
the wrapper has the second alone. C++ gives a vector that is not `const` to
that one, and a Julia vector is never `const`:

```julia
t = Cint[1, 2, 3]
M.vec_tally(t)                           # 2006: int tally(std::vector<int>&), which appends the sum
t                                        # Int32[1, 2, 3, 6]
```

A library built by an earlier RepliBuild gets all of this on a rebuild, not on
a re-wrap. Code that used the object a vector-returning function gave back now
gets a `Vector`: use the `_held` name where you need the object.

## std::span and other views of elements

A view is a pointer and a count over elements somebody else owns: `std::span<const T>`,
`std::span<T>`, abseil's `Span<T>`, a library's own class of that kind. A parameter
that is one, by value, by `const&` or by `&&`, takes a Julia vector:

```julia
M.ev_sum(Cint[1, 2, 3])                  # 6      (long sum(std::span<const int>))
M.ev_sum(1:100)                          # 5050: converted first
v = [1.0, 2.0]
M.ev_scale(v, 3.0)                       # void scale(std::span<double>, double)
v                                        # [3.0, 6.0]: the function wrote into v
M.ev_table()                             # Int32[2, 3, 5, 7, 11]   (std::span<const int> table())
```

- **Nothing is copied when the vector already holds exactly `T`**: a `Vector{T}`, or a
  contiguous `@view` of one. C++ reads your vector's own memory. Any other vector is
  converted to one for the call, and an element that does not fit is an
  `InexactError`.
- **Where the elements are not `const`, the function writes into your vector**, so
  it has to be a `Vector{T}` or a contiguous `@view` of one. Anything else is an
  `ArgumentError` that says so. What a function wrote before it threw stays written.
- A span of `char` takes bytes: a `Vector{UInt8}`, and where it is only read
  `codeunits(s)` for a string `s`. A type made for text takes the string itself:
  [std::string_view](@ref "std::string_view").
- The view is good for the call and no longer. A function that keeps it reads
  memory Julia may have freed.
- **A view a function returns by value is a `Vector{T}`**, a copy of the elements
  it is over. `<name>_struct` returns the view itself, as `<name>` did before; pass it
  on where a view is taken, for as long as the library keeps the elements: a view over a
  C++ vector made from a Julia one you passed to that same call is over memory that is gone.
- Where C++ also has an overload that takes a `std::vector`, a pointer to the same
  elements or a `std::initializer_list` there, a Julia vector goes to that one, as it
  did, and the view takes only its own struct. Beside a view of another element
  type, each takes a vector of exactly its own.
- A `std::span<T, 4>` takes a vector of exactly 4; any other length is an
  `ArgumentError`.
- Not converted: a `Span<T>&` the function may change, a view returned by
  reference, and elements a vector is not converted for either
  ([std::vector](@ref "std::vector")).

A library built by an earlier RepliBuild gets this on a rebuild, not on a re-wrap.

## std::initializer_list

A function or constructor written to be called with a list of values,
`f({1, 2, 3})`, takes a parameter declared `std::initializer_list<T>`. Pass it a
Julia vector or a tuple:

```julia
M.il_take_ints((3, 1, 2))                # int take_ints(std::initializer_list<int>), take_ints({3, 1, 2})
M.il_take_ints([3, 1, 2])                # the same
M.il_take_strings(["alpha", "beta"])     # int take_strings(std::initializer_list<std::string>)

bag = M.ManagedBag((10, 20))             # Bag::Bag(std::initializer_list<int>), new Bag{10, 20}

a, b = M.il_make_box(11), M.il_make_box(22)
M.il_take_boxes([a, b])                  # int take_boxes(std::initializer_list<std::shared_ptr<Box>>)

M.il_take_nested([[1, 2, 3], [], [4]])   # int take_nested(std::initializer_list<std::initializer_list<int>>)
M.il_take_complex([1.5 + 2im, 3])        # int take_complex(std::initializer_list<std::complex<double>>)
```

- An element is a number, a `Bool`, an enum, a pointer, a struct of the library
  that is plain data, a `std::complex` (a `ComplexF64` or `ComplexF32`), a
  `std::string`, or an object of a class C++ can copy: one a function returned
  (a `std::shared_ptr`), one you made with `ManagedX(…)`, or a pointer to one.
  Numbers are
  converted as they are for a `std::vector`, and one that does not fit is an
  error before any C++ runs.
- An element can be a list itself, to any depth: pass vectors or tuples of
  vectors or tuples. The rows may differ in length.
- **Each element is a copy**, destroyed when the call returns or throws. Your
  objects stay yours. `RepliBuild.move(x)` as an element gives `x` up.
- The list lasts for the call, as in C++. A function that keeps the list
  itself, and not its elements, keeps the address of memory that is gone.
- The wrapper's own struct for the list, filled in by hand, still passes.

Where another function of the same name takes a `std::vector`, or a pointer to
the same elements, a Julia vector goes there, and **a tuple reaches the
list**. Where another takes a `std::array`, a tuple goes there and a vector
reaches the list. Between two lists the element type picks, and has to match
exactly (`Cint[1, 2]` for `int`, `(1.5, 2.5)` for `double`). Two lists whose
elements are the same to Julia, such as `int` and an enum, take neither:

```julia
M.il_beside_vector([1, 2])               # int beside_vector(const std::vector<int>&)
M.il_beside_vector((1, 2))               # int beside_vector(std::initializer_list<int>)
M.il_by_element(Cint[1, 2])              # int by_element(std::initializer_list<int>)
M.il_by_element((1.5, 2.5))              # int by_element(std::initializer_list<double>)
```

A list of `std::pair`s takes `Pair`s (`["a" => 1, "b" => 2]`), and one of
`std::tuple`s takes tuples: that is how a C++ map is written, `{{"a", 1}, {"b", 2}}`.

Not made from Julia: a list of `long double`, of a class's private type, and of elements that
cannot be copied (`std::unique_ptr`, nlohmann's `json_ref`), which C++ builds in
place from each value between the braces. `wrap` names each such type with the
reason. A library built by an earlier RepliBuild
gets all of this on a rebuild, not on a re-wrap.

## std::array

- A parameter declared `std::array<T, N>`, `const std::array<T, N>&` or
  `std::array<T, N>&&` takes a Julia tuple of `N` elements, or a `Ref` of one.
- A parameter declared `std::array<T, N>&`, which the function fills or
  changes, takes a `Ref{NTuple{N, T}}`, and what the function wrote is in it
  when the call returns.
- A function returning `std::array<T, N>` or `const std::array<T, N>&`
  returns the tuple.
- A `std::vector` of them is a Julia vector of tuples, wherever a
  [std::vector](@ref) is converted: taken, filled, and returned.

No TOML entry is needed. `T` is a number, an enum, `bool`, a pointer, a struct
of the library that is plain data, or another `std::array` of those:

| C++ | Julia |
|:----|:------|
| `std::array<double, 2>` | `NTuple{2, Float64}` |
| `std::array<int, 4>` | `NTuple{4, Int32}` |
| `std::array<Pt, 2>` (a library struct) | `NTuple{2, Pt}` |
| `std::array<std::array<double, 3>, 3>` | `NTuple{3, NTuple{3, Float64}}` |
| `std::vector<std::array<double, 2>>` | `Vector{NTuple{2, Float64}}` |
| `std::vector<std::vector<std::array<double, 2>>>` | `Vector{Vector{NTuple{2, Float64}}}` |

```julia
M.sa_sum2((1.0, 2.5))                    # 3.5    (double sum2(std::array<double, 2>))
M.sa_sum2((1, 2))                        # 3.0: a tuple of Int is converted
M.sa_isum4((1, 2, 3, 4))                 # 10     (long long isum4(const std::array<int, 4>&))
M.sa_trace3(((1, 0, 0), (0, 2, 0), (0, 0, 3)))   # 6.0  (double trace3(const std::array<std::array<double, 3>, 3>&))
M.sa_pts_sum((M.Pt(1, 2), M.Pt(3, 4)))   # 10.0   (double pts_sum(const std::array<Pt, 2>&))

# A polygon: its outline, then a hole.
polygon = [[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
           [(4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0)]]
M.sa_rings_points(polygon)               # 8      (size_t rings_points(const std::vector<std::vector<std::array<double, 2>>>&))
M.sa_square(2.0)                         # [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
                                         #        (std::vector<std::array<double, 2>> square(double))
v = [(1.0, 2.0)]
M.sa_vscale(v, 2.0)                      # void vscale(std::vector<std::array<double, 2>>&, double)
v                                        # [(2.0, 4.0), (2.0, -2.0)]

r = Ref{NTuple{4, Cint}}((0, 0, 0, 0))
M.sa_fill4(r, 5)                         # void fill4(std::array<int, 4>&, int)
r[]                                      # (5, 6, 7, 8)
```

- **The tuple is the array**: C++ reads its elements as they are, by value or
  by reference, and nothing is built or destroyed.
- **A tuple of other numbers is converted first**, element by element, as for
  a vector: `(1, 2)` passes where `std::array<double, 2>` is taken. An element
  that does not fit is an error before any C++ runs
  (`M.sa_bytes_sum((1, 2, 3, 256))` is an `InexactError` for
  `std::array<unsigned char, 4>`). A tuple of another length is refused.
- **Where the function writes the array, pass a `Ref` of exactly its tuple
  type**, `Ref{NTuple{4, Cint}}` for `std::array<int, 4>&`: the function
  writes into it. A tuple, or a `Ref` of a tuple of other numbers, is an
  `ArgumentError` that names the type to use.
- An enum's elements are integers, going in and coming back, as in a vector;
  an enum value passes too (`M.sa_colors_code((M.Red, M.Green, M.Blue))`).
- **Two overloads that each take a tuple of as many elements**
  (`int pick(const std::array<int, 2>&)` beside
  `int pick(const std::array<double, 2>&)`) each take only their own element
  type: `M.sa_pick(Cint.((1, 2)))` reaches the first and
  `M.sa_pick((1.0, 2.0))` the second. `M.sa_pick((1, 2))`, a tuple of `Int`,
  reaches neither and is a `MethodError`.

### What comes back

A function that returns a `std::array` returns its tuple, by value and by
`const&` alike. Returned by `const&`, the tuple is a copy of the array the
library keeps, made when you call:

```julia
o = M.sa_origin()                        # (1.5, 2.5)    (std::array<double, 2> origin())
x, y = o                                 # x == 1.5, y == 2.5
M.sa_pick(o)                             # 2: it goes back where the array is taken
M.sa_basis(1)                            # (0.0, 1.0, 0.0)  (const std::array<double, 3>& basis(int))
M.sa_identity3()[2][2]                   # 1.0
```

What such a function returned before stays reachable under a second name:
`<name>_struct` for one returned by value gives the struct the wrapper has for
the array, and `<name>_ptr` for one returned by `const&` gives the address of
the library's own array. Neither is written where the library has a function
of that name.

```julia
M.sa_origin_struct()                     # array_double_2UL((1.5, 2.5))
M.sa_basis_ptr(1)                        # Ptr{array_double_3UL}(…)
convert(NTuple{2, Float64}, M.sa_origin_struct())   # (1.5, 2.5)
```

The struct goes wherever the tuple is taken, a vector of them included, and a
`Vector` of the struct passed to a function that rewrites it (a parameter
declared `std::vector<std::array<T, N>>&`) gets back what the function wrote,
as structs. Read
it through `convert`, not through its one field: the field is named by the
C++ standard library the library was built against, and that name differs
between them.

A struct member declared `std::array<T, N>` is that struct too: `convert` reads it,
and [`RepliBuild.setmember!`](@ref "Members of an object") takes the tuple.

```julia
d = RepliBuild.member(frame, :dims)                 # std::array<int, 3> dims
convert(NTuple{3, Cint}, d)                         # (1, 2, 3)
RepliBuild.setmember!(frame, :dims, (4, 5, 6))
```

A library built without `-fstandalone-debug` in `[compile] flags` may leave the
wrapper with no struct for such a member. It then reads as bytes, and
`reinterpret(NTuple{3, Cint}, d)` gives the tuple; writing is the same.

### What is not a tuple

- A pointer to a `std::array`, and an array of `long double` or of a class
  that is not plain data. These are what they were.
- A library compiled as C++11: from C++14 on, the build can tell an array of
  `N` elements from a class that only looks like one, and only then converts
  it. A class template of the library's own named `array` is asked the same
  way: converted when it holds its elements and nothing else, and kept as its
  struct when it holds more.

`wrap` lists the array types it converts, and those it does not, with the
reason. A library built by an earlier RepliBuild gets all of this on a
rebuild, not on a re-wrap.

## std::complex

A `std::complex<double>` takes a `ComplexF64`, and a `std::complex<float>` a
`ComplexF32`. No TOML entry is needed.

```julia
M.cm_abs_value(3.0 + 4.0im)              # 5.0    (double abs_value(std::complex<double>))
M.cm_abs_ref(3 + 4im)                    # 5.0    (double abs_ref(const std::complex<double>&))

r = Ref(1.0 + 2.0im)
M.cm_rotate(r)                           # void rotate(std::complex<double>&)
r[]                                      # -2.0 + 1.0im

M.cm_sum_im([1.0 + 2.0im, 3.0 + 0.0im])  # double sum_im(const std::vector<std::complex<double>>&)
v = [1.0 + 2.0im]
M.cm_conj_all(v)                         # void conj_all(std::vector<std::complex<double>>&): writes v
M.cm_span_scale(v, 2.0)                  # void span_scale(std::span<std::complex<double>>, double): writes v

z = M.cm_twice(1.0 + 2.0im)              # complex_double: std::complex<double> twice(std::complex<double>)
convert(ComplexF64, z)                   # 2.0 + 4.0im
convert.(ComplexF64, M.cm_ramp(3))       # std::vector<std::complex<double>> ramp(int)
```

- Any Julia complex number is converted to the type C++ takes. A real number is not
  one: write `complex(3.0)`. In a vector, a list or a container real numbers pass too.
- A parameter the function writes takes a `Ref` of exactly the type,
  `Ref{ComplexF64}`. A number there is an `ArgumentError` that says so.
- **What a function returns is the wrapper's struct**, `complex_double` or
  `complex_float`, alone and in a vector. `convert` gives the Julia number, and the
  struct goes wherever the number is taken. Read it through `convert`, not through
  its field, whose name is the C++ standard library's.
- Beside another function of the same name, a number goes where it went before.
  Between `std::complex<double>` and `std::complex<float>` the type picks, and has to
  match exactly. Beside a function that takes something else there than a number, pass
  the struct: `convert(M.complex_double, z)`.
- Not converted: a pointer to one (`std::complex<double>*`), which takes a `Vector` or
  a `Ref` of the struct, and a `std::complex<long double>`.

Vectors, numbers and complex members get this on a re-wrap.

## std::pair and std::tuple

A function that takes a `std::pair` of plain data takes a Julia `Pair`, or a tuple of
two; one that takes a `std::tuple` takes a tuple. No TOML entry is needed.

```julia
M.tp_pair_sum(3 => 2.5)                  # double pair_sum(std::pair<int, double>)
M.tp_pair_sum((3, 2.5))                  # the same
M.tp_tup_sum((1, 2.5, 3))                # double tup_sum(std::tuple<int, double, char>)

r = Ref(3 => 2.5)
M.tp_pair_swap_in(r, 4)                  # void pair_swap_in(std::pair<int, double>&, int)
r[]                                      # 7 => 5.0

p = M.tp_pair_make(3, 2.5)               # pair_int_double: std::pair<int, double> pair_make(int, double)
convert(Pair, p)                         # 3 => 2.5
convert(Tuple, M.tp_tup_make(1, 2.5, 3)) # (1, 2.5, 3), in C++'s order: std::tuple<int, double, char> tup_make(int, double, char)
```

- Each element is converted to the type C++ takes, and one that does not fit is an
  error before any C++ runs. An element is a number, a `Bool`, an enum (or its
  integer), a pointer, a complex number, a struct of the library that is plain data,
  or another such pair or tuple. A tuple of another length is refused.
- By value, by `const&` and by `&&` a `Pair` or a tuple goes as it is. A parameter the
  function writes takes a `Ref` of one, which holds the result after the call,
  converted back to the `Ref`'s own type. A `Pair` or a tuple itself is an
  `ArgumentError` there that says so.
- **What a function returns is the wrapper's struct**, as it was. `convert` gives the
  `Pair` or the tuple, and the struct goes wherever one is taken. Read a tuple through
  `convert`, never through the struct's fields: their names and their order are the
  C++ standard library's own. A pointer to one (from a function that returns
  `const std::tuple<…>&`) is read with `convert(Tuple, unsafe_load(p))`.
- Beside another function of the same name, a value goes where it went before. Two
  functions that take pairs of other elements, or tuples of as many, each take only
  their own element types exactly: `Cint(1) => 2.0`. Where both would take the value
  (a tuple of two, beside `std::pair<int, double>` and `std::tuple<int, double>`), and
  beside a function that takes any pointer there, neither does: pass the struct,
  `convert(M.tuple_int_double, (1, 2.0))`.
- Not converted: a pair or a tuple with a string, a container or any other element that
  is not plain data, one of references, and a pointer to one. Inside a container each
  of those with a string is a `Pair` or a tuple already
  ([Maps, sets, lists and optionals](@ref)).

A library built by an earlier RepliBuild gets this on a rebuild, not on a re-wrap.

## Maps, sets, lists and optionals

Every other C++ container is a Julia collection too, without a line in the
TOML: the standard library's and a library's own.

| C++ | What you get | What you can pass |
|:----|:-------------|:------------------|
| `std::map`, `std::unordered_map`, a library's own map | `Dict{K,V}` | a `Dict`, or any collection of pairs |
| `std::set`, `std::unordered_set`, a library's own set | `Set{T}` | a `Set`, or any collection |
| `std::deque`, `std::list`, `std::forward_list`, a library's own sequence | `Vector{T}` | a vector, or any collection |
| `std::multimap` | `Vector{Pair{K,V}}`, in C++'s order | a vector of pairs, or a `Dict` |
| `std::multiset` | `Vector{T}`, in C++'s order | a vector, or any collection |
| `std::vector` of a class | `Vector` of objects | a vector of objects |
| `std::optional<T>`, a library's own optional | a `T`, or `nothing` | a `T`, or `nothing` |
| `std::variant<A, B>` | the value it holds | a value of any of its types |

```julia
M.lib_make_ages()                        # Dict{String, Int32}             (std::map<std::string, int> make_ages())
M.lib_take_ages(Dict("ann" => 31))       # int take_ages(const std::map<std::string, int>&)
M.lib_take_ages(["ann" => 31])           # the same, from pairs

M.lib_make_words()                       # Set{String}                     (std::set<std::string> make_words())
M.lib_take_queue(1:3)                    # int take_queue(const std::deque<int>&)

M.lib_maybe_int(3)                       # 3                               (std::optional<int> maybe_int(int))
M.lib_maybe_int(0)                       # nothing
M.lib_take_maybe_int(nothing)            # int take_maybe_int(std::optional<int>)

M.lib_make_any(1)                        # a String here                   (std::variant<int, std::string, Tag> make_any(int))
M.lib_take_any(5)                        # int take_any(const std::variant<int, std::string, Tag>&)
```

- **Everything is copied, each way**, as for a `std::vector`. A `Dict` you got
  from a function is yours: changing it changes nothing in C++.
- **They nest, to any depth.** `std::map<std::string, std::vector<int>>` is a
  `Dict{String, Vector{Int32}}`. A `std::pair` inside a container is a `Pair`
  and a `std::tuple` a tuple; for one that a function takes or returns by itself see
  [std::pair and std::tuple](@ref "std::pair and std::tuple").
- An element is a number, a `Bool`, an enum, a pointer, a string, a struct of
  the library that is plain data, or an object. Numbers are converted, and one
  that does not fit is an error before any C++ runs. An enum's elements are
  values of the wrapper's enum, and integers are taken too.
- **An element that is an object is a copy of its own**, held like any object a
  function returns ([Objects returned by value](@ref)): it passes where the
  library takes the class, and its destructor runs when Julia collects it, or
  at `RepliBuild.release!`. What you pass is copied too, except an element given
  with `RepliBuild.move`.
- Two keys that are different in Julia and equal to the library (a map that
  ignores case) are an `ArgumentError`, and the function is not called.
- A `variant` picks the type your value has exactly, else the one it converts
  to. A value that could be two of them as well as each other is an
  `ArgumentError` naming the types.

### A container the function fills or changes

At a parameter declared `std::map<K, V>&`, with no `const`, your own `Dict`,
`Set` or `Vector` is overwritten with what the function left, once the call has
returned. A call that throws leaves it as it was.

```julia
ages = Dict("ann" => 31, "bob" => 7)
M.lib_grow_ages(ages)                    # void grow_ages(std::map<std::string, int>&)
ages                                     # Dict("bob" => 7, "zed" => 26)
```

For an optional or a variant pass a `Ref` that can hold any result:
`r = Ref{Union{Nothing, String}}(nothing); f(r); r[]`.

### The C++ container itself

A function that returns one by value has a second name, with `_held`, which
returns the C++ object as it is. One that returns `const T&` has a second name
with `_ptr`, the address of the library's own. Either passes wherever the type is
taken, without a copy. They are the way to keep what a Julia copy does not have:
a `std::map`'s order, or one large object handed from call to call. `wrap` lists
every function that has one.

```julia
h = M.lib_make_ages_held()               # the std::map itself
M.lib_grow_ages(h)                       # writes into h
M.lib_take_ages(h)
```

### Vectors of bool

C++ packs a `std::vector<bool>` into bits. In Julia it is a vector like any other: a
`Vector{Bool}` or a `BitVector` goes in, and a `Vector{Bool}` comes back.

```julia
M.count_set([true, false, true])         # int count_set(const std::vector<bool>&)
M.count_set(x .> 0)                      # a BitVector passes as it is

mask = M.make_mask(100)                  # Vector{Bool}                    (std::vector<bool> make_mask(int))

v = trues(3)
M.invert(v)                              # void invert(std::vector<bool>&)
v                                        # BitVector: 0 0 0
```

- **By a reference the function writes**, pass a `Vector` or a `BitVector`: it is
  overwritten with what the function left, once the call has returned.
- `RepliBuild.member` and `setmember!` read and write one that is a member, and it
  nests: a `std::vector<std::vector<bool>>` is a `Vector{Vector{Bool}}`.
- `M.std_vector_bool(v)` makes one that lasts, `M.make_mask_held(100)` is the C++
  object itself, and `M.name_ptr()` the address of one returned by `const&`.
- `RepliBuild.elements(x)` reads one where it is, by index. It does not write: no
  element has an address. Change a copy and pass or assign that.
- A class of the library's own that hands out values and not references (a bit set, a
  packed array), and can be built from them, is a Julia vector in the same way, or a
  `Set` where it declares a `key_type`. `std::bitset` has no way to visit its bits and
  stays a struct.

### Overloads

Where other functions have the same name and as many arguments, each container
takes a value of its own form only: a `Dict` for a map, a `Set` for a set, a
`Vector` for a sequence. Between two maps, or two sequences, the element types
pick, and have to match exactly (`Dict{String,Int32}` for
`std::map<std::string, int>`). Where the elements are objects of a class, a held
object and a `Managed` one both count as that class. With tinygltf, whose `Value`
is made from a `std::vector<Value>`, a `std::map<std::string, Value>` or a
`std::vector<unsigned char>`, among others:

```julia
a = T.ManagedValue([T.ManagedValue(1), T.ManagedValue(2)])     # Value(const std::vector<Value>&)
o = T.ManagedValue(Dict("n" => T.ManagedValue(1)))             # Value(const std::map<std::string, Value>&)
T.ManagedValue(C_NULL)                                         # ERROR: names the functions it could be for
```

As between two vectors, `Any[]` and an untyped pointer call neither function, and
the C++ object itself goes to the function that takes its type.

Where another function takes what you would pass,
it goes there, as it always did: a vector beside a `std::vector` or a pointer to the
same elements, a number beside an `int` where this one takes a `std::optional<int>`. Pass the
`_held` object to reach the other.

### What is not converted

- A class of the library's with `begin()` and `end()` that cannot be built from
  its elements: it is more than they are, and stays the object it is.
- A container whose elements C++ cannot copy (`std::vector<std::unique_ptr<T>>`).
  You hold the C++ container itself, Julia ends it once, and
  [`RepliBuild.elements(x)`](@ref "Reading a container where it is") reads it.
- `std::stack`, `std::queue` and `std::priority_queue`, which have no way to
  visit their elements; `std::any`. A view (`std::span`) has
  [rules of its own](@ref "std::span and other views of elements").
- A pointer to a container (`std::map<K, V>*`). Pass one made with the module's own
  function, `M.std_map_std_string_int()` ([A container the library keeps](@ref)).

`wrap` names each type it found and does not convert, with the reason. A library
built by an earlier RepliBuild gets all of this on a rebuild, not on a re-wrap.

## Members of an object

A struct or a class of the library often holds containers, strings, smart pointers
and atomics. `RepliBuild.member` reads one from the C++ object, and
`RepliBuild.setmember!` writes one:

```julia
r = M.lib_make_record()                             # Record make_record(), held by Julia

RepliBuild.member(r, :numbers)                      # Int32[1, 2, 3]            (std::vector<int> numbers)
RepliBuild.member(r, :attrs)                        # Dict{String, Int32}       (std::map<std::string, int> attrs)
RepliBuild.member(r, :note)                         # "noted", or nothing       (std::optional<std::string> note)
RepliBuild.member(r, :middle, :inner, :text)        # C++'s r.middle.inner.text
r.numbers                                           # the same as `member(r, :numbers)`

RepliBuild.setmember!(r, :numbers, 1:10)
RepliBuild.setmember!(r, :attrs, Dict("POSITION" => 0))
RepliBuild.setmember!(r, :note, nothing)
RepliBuild.setmember!(r, :middle, :inner, :text, "new")

j = M.lib_the_job()                                 # Job* the_job(), the library's own
RepliBuild.member(j, :count)                        # 3                         (std::atomic<int> count)
RepliBuild.setmember!(j, :count, 5)
RepliBuild.member(j, :owned)                        # a Ptr{Part}, or nothing   (std::unique_ptr<Part> owned)
```

Both take an object a function returned, a `Managed` object, a factory class's object,
or a pointer the library gave you. A name after a name goes into a struct held by value.

| The member | You read | You write |
|:-----------|:---------|:----------|
| a container, an optional, a variant | what a function returning one gives | what a function taking one takes |
| `std::string` | a `String` | any string |
| `std::wstring` and its kin, `std::filesystem::path` | a `String` | any string |
| `std::string_view`, a library's own view of characters | a `String` | no |
| `std::atomic<T>`, or a class with `load()` and `store(v)` | the value, loaded | a value, stored |
| `std::shared_ptr<X>`, `std::unique_ptr<X>`, a library's own | a `Ptr{X}`, or `nothing` when empty | no |
| a number, an enum, a pointer, an array, a struct of plain data | its value | a value of its type |
| `std::array<T, N>` | the wrapper's struct; `convert(NTuple{N, T}, x)` is the tuple | a tuple, a vector of `N`, or the struct |
| `std::complex<T>` | the wrapper's struct; `convert(ComplexF64, x)` is the number | a complex number, or the struct |
| `std::pair<A, B>` | the wrapper's struct, with fields `first` and `second` | when both are plain data, a `Pair`, a tuple of two, or that struct |
| `std::tuple<…>` | the wrapper's struct; `convert(Tuple, x)` is the tuple | when all are plain data, a tuple, or that struct |

- **What you read is a copy**, as the member is now. Changing it changes nothing in
  C++ until you write it back. A pointer read from a smart pointer is good for as
  long as the object holds what it points at.
- **A write is C++'s own assignment.** The new value is made first, so a value that
  does not fit is an error and the member stays as it was. What the member held is
  destroyed by C++.
- The object belongs to the library as much as to you. Whether it may be changed at
  that moment, and whether another thread is reading it, RepliBuild cannot know.
  `private` is not checked.
- Refused with an `ArgumentError` that gives the reason: writing a `const` member, a
  reference, a smart pointer (which side would own the object?), a view of characters (it
  would point at a Julia string's memory after the call is over), a struct that has one of the
  first two, or a member of a class C++ does not copy as plain bytes. For the last,
  write that object's own members, by a longer path.
- **A `std::pair` member's halves have names**, which works whatever they are:
  `RepliBuild.member(r, :pr, :first)`, `RepliBuild.setmember!(r, :pr, :second, 2.5)`.
  One of plain data also takes a `Pair` whole, `RepliBuild.setmember!(r, :pr, 1 => 2.5)`,
  and reads as `convert(Pair, RepliBuild.member(r, :pr))`.
- **A `std::tuple` member has no names for its elements**: C++ gives none. One of plain
  data takes a tuple whole, and reads as `convert(Tuple, RepliBuild.member(r, :tup))`. To
  read or change any other, call a function of the library with the object, or with
  `RepliBuild.memberptr(r, :tup)`.
- **A struct you copied out of C++ has no members to read this way**
  (`unsafe_load(p)`, `r[]`): what a container or a string owns is not in the copy.
  That is an `ArgumentError` too. Use the object or the pointer.
- **The address of a member**, C++'s `&x.a.b`, is `RepliBuild.memberptr(x, :a, :b)`.
  It is how an object held by value inside another goes to a function or a method:

  ```julia
  a = M.lib_the_assembly()                            # struct Assembly { Part main; Part& chosen; std::string title; … }
  p = RepliBuild.memberptr(a, :main)                  # Ptr{Part}, the assembly's own
  M.lib_part_id(p)                                    # int part_id(const Part&)
  M.lib_Part_id(p)                                    # Part::id()
  M.lib_append_to(RepliBuild.memberptr(a, :title), "!")   # void append_to(std::string&, const char*)
  ```

  It is typed as the member's class or number, an array's points at its first element,
  and it is a `Ptr{Cvoid}` where the wrapper has no type for it, as for a
  `std::string`. A reference member gives the address of what it refers to. The pointer
  is good while the object that holds the member lives, so keep that object
  (`GC.@preserve`) while you use it. A bitfield has no address, and a struct you copied
  out of C++ holds no object: both are an `ArgumentError`. A wrapper from an earlier
  RepliBuild gets the types on a re-wrap.
- An object C++ passes to your own function as `const T&` arrives as its address, and its
  members read the same way:
  `M.tvb_each(msg -> length(RepliBuild.member(Ptr{M.Msg}(msg), :payload)), 3)`.
- A `std::function` member, a mutex and a container RepliBuild does not
  convert ([What is not converted](@ref "Maps, sets, lists and optionals")) read as bytes, and are not
  written. `wrap` names the container types.

A library built by an earlier RepliBuild gets this on a rebuild. Until then a string
member reads, and nothing says which plain members are `const`: do not use
`setmember!` with such a wrapper.

## Reading a container where it is

A function that returns a container gives you a copy of it, and so does
`RepliBuild.member`. `RepliBuild.elements` copies nothing: it reads the C++
container itself, one element at a time.

```julia
h = M.held_iota_held(5)                     # the std::vector<int> itself
v = RepliBuild.elements(h)
length(v)                                   # 5
v[3]                                        # 3
sum(v)                                      # 15
v[3] = 700                                  # written into the C++ vector
collect(v)                                  # an ordinary Vector{Int32}, a copy

m = M.held_the_model()                      # Model& the_model(), the library's own
RepliBuild.elements(m, :parts)[2]           # a Ptr{Part}: the second of std::vector<Part> parts
RepliBuild.elements(m, :attrs)["NORMAL"]    # 1, from std::map<std::string, int> attrs
RepliBuild.elements(M.held_Model_numbers_ref(m))    # std::vector<int>& numbers_ref()
```

It takes a container you hold (what a `_held` function returns), a pointer to one that a
function of the library returned (`T&`, `T*`, and the `_ptr` form of `const T&`), or an
object and the name of its member, by the path `RepliBuild.member` takes.

| The C++ container | You get | You can |
|:------------------|:--------|:--------|
| `std::vector`, a library's own array | an `AbstractVector` | index, loop, write plain data with `v[i] = x` |
| `std::map`, `std::unordered_map` | an `AbstractDict` | loop, `m[key]`, `haskey`, `get` |
| `std::set`, `std::unordered_set` | an `AbstractSet` | loop, `x in s` |
| `std::list`, `std::deque`, a multimap or multiset | a sequence | `length`, loop, `collect` |

- **An element** that is a number, an enum or a struct of plain data is its value, and a
  string is a `String`. An object of a class is a `Ptr` to it, not a copy: pass it to the
  library's functions, or read it with `RepliBuild.member(p, :name)`. A container inside
  the container is a view of its own, so `RepliBuild.elements(m, :rows)[2][1]` works, and a
  smart pointer is the address it holds, or `nothing`.
- **The view follows the container.** Each read asks the C++ object, so if the library
  makes it longer you see the new elements, and an index that is gone is a `BoundsError`.
  A view of an element the library has removed is an error too.
- **How long it is good for.** A view of something you hold keeps it alive; after
  `RepliBuild.release!` it is an error to use. A view through a pointer is good for as long
  as the pointer is: when the library destroys the container, nothing can tell you. A
  `Ptr` to an element is good until the library moves that element, and a `std::vector`
  that grows moves all of them.
- **A loop over a map, a set or a list** reads the elements once, when it starts. A loop over
  an array reads each one when it gets there.
- `m[key]` and `x in s` are the C++ container's own lookup, with its own idea of
  equal keys. A type that has none gives an `ArgumentError`; loop over it instead.
- Writing is refused with an `ArgumentError` where C++ would not allow it (a `const`
  member, a `const T&` the library returned) and for an element that is not plain data.
- Passing a view to a function that takes the container passes a copy of the elements.
  Pass the held object or the pointer to pass the container itself.

An optional, a variant and a tuple are values and have no elements: `RepliBuild.member`
reads them.

### A container the library keeps

A Julia vector you pass becomes a C++ one for the length of the call. A function that
keeps the address of what it is given needs one that lasts. The module has a function
that makes one for every vector, list, set and map type its functions and structs use,
behind a pointer too:

```julia
x = M.std_vector_int([1, 2, 3])             # a std::vector<int> holding a copy
M.held_keep(x)                              # void keep(const std::vector<int>& v) { kept = &v; }
M.held_kept_sum()                           # 6
M.held_append(x, 4)                         # void append(std::vector<int>&, int): writes into x
collect(RepliBuild.elements(x))             # Int32[1, 2, 3, 4]

ages = M.std_map_std_string_int(Dict("ann" => 31))      # std::map<std::string, int>
bag = M.make_Bag(1:3)                       # a container class of the library's own
```

- It lasts until Julia collects it, or `RepliBuild.release!(x)` ends it. Keep `x` for as
  long as the library uses it.
- It passes as itself by reference and by pointer, and what the library writes is in
  it. By value C++ makes its own copy.
- The name is the C++ type's, without the allocator, the comparator and the hash the
  standard library fills in: `std_vector_std_string`, `std_unordered_map_int_double`. For a
  class of the library's it is `make_` and the class. With no argument the container is empty.
- A `std::optional`, a `std::variant`, a pair and a tuple have none: pass the value, or
  `nothing` for an empty optional.
- None is exported. Where two C++ types would have the same name, neither has a maker, and
  `wrap` says so.
- Where two functions of one name differ only in what their vector holds, a held object
  does not say which one you mean, and the call is an ambiguity error. Pass
  `RepliBuild.elements(x)` (its elements are copied), or a Julia vector.

A library built by an earlier RepliBuild gets this on a rebuild.

## Containers

A function that reads a `std::vector` of plain data takes a Julia vector
([std::vector](@ref "std::vector")). To build a container up in C++ instead,
and hand it to functions that change it, list it in
[`[types] templates`](toml.md#C-templates-and-containers). Each gets a
constructor function, and behaves like a Julia collection:

```julia
v = create_std_vector_double()        # std::vector<double>
push!(v, 1.0)
push!(v, 2.0)
length(v)                             # 2
v[1]                                  # 1.0

shapes_total_area(v)                  # double total_area(const std::vector<double>&)
```

`std::vector`, `std::string`, `std::map` and `std::unordered_map` are
supported this way, with `aot_thunks = true` too.

### Objects returned by value

A function that returns a `unique_ptr`, a `shared_ptr`, or a library class with
a destructor by value returns the C++ object itself. Julia holds it where C++ built it, and runs its destructor when the
object is collected. A container comes back as a Julia collection
([std::vector](@ref "std::vector"), [Maps, sets, lists and optionals](@ref)); the same function with `_held`
after its name returns the object, which is what the examples here use:

```julia
v = M.own_iota_held(5)       # std::vector<int> iota(int), as the C++ object
M.own_sum(v)                 # long sum(const std::vector<int>&): 10
M.own_append(v, 7)           # void append(std::vector<int>&, int): writes into v
M.own_sum(v)                 # 17
```

It passes wherever the function takes a reference or a pointer to that type.
`Ref(v)` passes the same object, so code written for earlier wrappers keeps
working. It is no object of another type: passed where the function takes
another class, it is an `ArgumentError` that names both types.

A smart pointer (`std::shared_ptr<Box>`, `std::unique_ptr<Box>`) comes back
the same way, and passes where the function takes the `Box` it points at, as
`s->get()` does in C++: as the object of a `Box` method, at a `Box*` or a
`Box&`, and at a pointer to a base `Box` begins with. `RepliBuild.pointee(x)`
is the address of the object, typed as the wrapper's struct:

```julia
s = M.sp_make_shared_box(7)    # std::shared_ptr<sp::Box> make_shared_box(int)
M.sp_Box_get(s)                # int sp::Box::get() const: 7
M.sp_read_box(s)               # int read_box(const sp::Box*): 7
M.sp_use_count(s)              # long use_count(const std::shared_ptr<sp::Box>&): 1

p = RepliBuild.pointee(s)      # Ptr{Box}: what s.get() gives in C++
GC.@preserve s M.sp_Second_second_value(M.Box_as_Second(p))   # a second base: 700
```

The address is valid while `s` holds the object: keep `s` reachable while
you use it (`GC.@preserve s`). Pass `pointee(s)` where the call is a
`MethodError`: at a `Box&` beside an overload that a smart pointer could be
meant for (`f(const Other&)` where the library hands out a
`std::shared_ptr<Other>` too, `f(const Box*)`, `f(void*)`). Pass it, too, to
reach a base that is not at the start of the object, as above. A smart pointer that
holds no object is an `ArgumentError` wherever the object is wanted. A
library's own handle class whose `operator->` or `get()` returns a pointer to
an object works the same way: RepliBuild asks the compiler which types those
are, so a package gets this when it is built again.

Julia's collector does not see the memory a C++ object owns. Release a large
one when you are finished with it, instead of waiting for collection:

```julia
RepliBuild.release!(v)       # runs the destructor now
M.own_sum(v)                 # ERROR: this C++ `vector<int, …>` was released, and is no longer an object.
```

A library class comes back the same way. Its fields read as they do on the
struct, and its methods take it as their object:

```julia
t = M.own_Shape_tracked(shape, 17)    # Tracked Shape::tracked(int) const
M.own_Tracked_value(t)                # int Tracked::value() const: 17
```

A type with nothing to end (plain data, or a class whose destructor does
nothing) is returned as a plain Julia struct, as before.

RepliBuild learns what a type needs from the compiler, in a small file it
compiles with your library. That file has to be able to name the type, which
it can for anything a header declares and for standard types. A class
defined only in a `.cpp` file is out of its reach: an object of it (or a
smart pointer to it) comes back as raw bytes that nothing ends, the wrapper
says so in a comment beside the call, and `wrap` lists such functions.
Declare the class in a header to fix that.

### Objects passed by value

Where a function takes such a type by value, it gets a **copy**, made by the
type's own copy constructor, and your object stays yours:

```julia
v = M.own_iota_held(100)
M.own_Shape_keep(shape, v)   # long Shape::keep(std::vector<int>): the library keeps its copy
M.own_sum(v)                 # 4950: v is untouched
```

`copy(v)` makes a second object the same way.

To hand the object over without copying it, say so. The call takes it, as
`f(std::move(v))` does in C++, and the object is spent:

```julia
M.own_Shape_keep(shape, RepliBuild.move(v))
M.own_sum(v)                 # ERROR: this C++ `vector<int, …>` was moved into a C++ call, which took it, …
```

A type C++ cannot copy (`std::unique_ptr`, a class with a deleted copy
constructor, a `std::vector` of either and a class that holds one) is always moved, with or without `move`:

```julia
b = M.own_Shape_boxed(shape, 77)      # std::unique_ptr<Tracked>
M.own_Shape_adopt(shape, b)           # int Shape::adopt(std::unique_ptr<Tracked>): 77
RepliBuild.isalive(b)                 # false
```

A smart pointer to a derived class goes where the function takes one to its base, as
it does in C++. The library makes the one the function takes, for the call, and it
shares the object with yours:

```julia
d = M.up_make_derived()               # std::shared_ptr<up::Derived>
M.up_use(d)                           # int use(std::shared_ptr<up::Base>)
M.up_use_ref(d)                       # int use_ref(const std::shared_ptr<up::Base>&)
M.up_take_unique(M.up_make_unique_derived())   # int take_unique(std::unique_ptr<up::Base>): takes it
```

A `std::unique_ptr` is taken only by value, and only where the base's destructor is
virtual. At a `const std::shared_ptr<Base>&` beside an overload that takes another
smart pointer by reference, the call stays a `MethodError`.
A package gets this when it is built again.

These rules need a package built with a RepliBuild newer than 4.6. A wrapper
made from an older build returns such an object as its raw bytes and lends
those bytes to a by-value parameter. Build the package again to get the
behaviour above.

## std::function

Where a function takes a `std::function` by value, by `const&` or by `&&`,
pass a Julia function: a named function, a closure, or any object you can
call.

```julia
M.fnl_apply_ref(x -> 2x, 21)          # int apply_ref(const std::function<int(int)>&, int): 42

seen = Int[]
M.fnl_each(i -> push!(seen, i), 3)    # int each(const std::function<void(int)>&, int)
seen                                  # [0, 1, 2]

M.fnl_fold(+, 2.5, 4.0)               # double fold(const std::function<double(double, double)>&, …): 6.5
```

No TOML entry is needed. Your function is called with C values, and what it
returns is converted to the C++ return type as a C return value is:

| The `std::function` takes | Your function is given |
|:--------------------------|:-----------------------|
| `int`, `double`, `bool` and the other numbers | The number |
| An enum | The integer it is stored as |
| `const int&` and other references to a `const` number | The number |
| `std::string`, `const std::string&`, `std::string&&` | A `String` |
| `const char*` | A `Cstring`; read it with `unsafe_string` |
| `float&`, `int*` | `Ptr{Cfloat}`, `Ptr{Cint}`; read and write with `unsafe_load` and `unsafe_store!` |
| A pointer or reference to an object (`const Item&`, `Item*`) | `Ptr{Cvoid}`, the object's address |
| A `std::string&` or `std::string*` your function is to fill | `Ptr{Cvoid}`, the string's address: `M.std_string(address)` reads and writes it |

```julia
M.fnl_measure(s -> length(unsafe_string(s)), "héllo")      # std::function<unsigned long(const char*)>: 5

v = Float32[1, 2, 3]                                       # std::function<void(float&, const float&)>
M.fnl_scale((x, by) -> unsafe_store!(x, unsafe_load(x) * by), v, 3, 2.5f0)
v                                                          # Float32[2.5, 5.0, 7.5]
```

A `std::string` in the call is a Julia `String`, and where the
`std::function` returns a `std::string`, your function returns any Julia
string. The text is copied each way, so the `String` you are given is yours to
keep, and bytes that are not valid UTF-8, or a NUL among them, arrive and
leave as they are:

```julia
M.fnl_spell(s -> ncodeunits(s), "abcd")                    # std::function<int(const std::string&)>: 4
M.fnl_decorate(uppercase, "hey")                           # std::function<std::string(const std::string&)>: "<HEY>"
M.fnl_repeat_text((s, n) -> s ^ n, "ab", 3)                # std::function<std::string(std::string, int)>: "ababab"
```

Where the C++ return type is `const char*`, your function returns a Julia string
too, or `nothing` for a null pointer. C++ is given an address there and may keep
it, so RepliBuild keeps the text for as long as C++ holds your function (for a
[virtual function](@ref "Implement a class's virtual functions"), until the object
is deleted):

```julia
M.ManagedComparator(Name = () -> "my order", Compare = f)  # virtual const char* Name() const
```

- Each different text is kept once. The same text is the same address at every
  call, and a later call never changes or frees what an earlier one returned.
- A function that returns a new text at every call therefore keeps them all. Where
  that is too much memory, return a pointer to characters you keep yourself.
- A string with a zero byte in it is an `ArgumentError`, as for any `const char*`.
- Where the return type is a `char*` that is not `const`, or a pointer to `unsigned
  char` or `signed char`, a string is an `ArgumentError`: C++ may write there. Return
  `pointer(buf)` of a byte buffer you keep.
- Only strings are kept. An array, a `Ref` or a pointer you return is yours to keep
  for as long as C++ may use it.

An object's address passes to any wrapper function that takes the object, and
reads as the wrapper's struct where there is one:

```julia
M.fnl_visit((item, out) -> unsafe_load(Ptr{M.Item}(item)).weight, 4)   # 6.0
```

A `std::string&` or a `std::string*` that is not `const` is a string C++ gave your
function to fill. Name it with the module's `std_string`, and write it:

```julia
M.fnl_fill_text(s -> (M.std_string(s)[] = "written"))      # std::function<void(std::string&)>: 7

function create_filter(keys, n, dst)                       # virtual void CreateFilter(…, std::string* dst) const
    append!(M.std_string(dst), my_filter_bytes(keys, n))   # text, or a Vector{UInt8}
    nothing
end
```

- `t = M.std_string(address)` is the C++ string itself, not a copy. `t[]` is its text,
  `t[] = text` replaces it, `append!(t, text)` adds to it.
- Use it only until your function returns. The string is C++'s, and Julia never frees it.
- The address must be that of a `std::string`. Nothing can check that.
- The address passes to a function of the library that takes the string, as before:
  `M.fnl_set_text(s, "written")`.

A wrapper made by an earlier RepliBuild gets this on a re-wrap.

A `std::function` whose call takes or returns any other class by value, or a
`long double`, is not made from a Julia function yet. `wrap` prints a line
naming each such type, and its parameters take only an existing object, as
before. A non-`const` `std::function&`, which the function may write to, takes
an existing object too.

A library built by an earlier RepliBuild gets all of this on a rebuild, not on
a re-wrap.

### A function the library keeps

A library may store the function and call it later. Nothing changes on your
side: your function stays alive for as long as C++ holds any copy of it, and
Julia lets go of it after C++ has destroyed the last one.

```julia
M.fnl_keep(x -> x + 1000, 1)          # void keep(const std::function<int(int)>&, int): stores a copy
GC.gc()
M.fnl_call_kept(0, 1)                 # 1001: called long after `keep` returned
```

### Errors in your function

An error your function throws comes out of the wrapper call that was running,
as the error it was:

```julia
M.fnl_apply_guarded(x -> error("not today"), 1)     # ERROR: not today
```

On the way, C++ sees it as a C++ exception and unwinds as it does for any
callable that throws, so the library's own cleanup runs. A library that
catches every exception catches this one too, and then you see no error:

```julia
M.fnl_apply_caught(x -> error("not today"), 1)      # -1: int apply_caught(…) { try { … } catch (...) { return -1; } }
```

Where C++ cannot throw, the error is kept instead: C++ is given a zero
result, your function is not called again during that call, and the call
throws the error when it returns. That is the case for a function C++ declares
`noexcept`, and for a call the library makes from a thread of its own while
your call waits.

```julia
M.fnl_apply_noexcept(x -> error("not today"), 1)    # ERROR: not today  (int apply_noexcept(…) noexcept)
```

When the library calls your function from its own thread after your call
returned, no Julia call is left to throw the error. It is printed, and C++ is
given a zero result.

One case ends the process, as it does in C++ for any callable that throws:
a function the library kept, called later from inside a function C++ declares
`noexcept`, where your function throws. Catch errors inside such a function.

### Threads

A library may call your function from threads it started, while your call
waits inside C++ or after it returned. Both work, and your function may
allocate there.

One arrangement hangs unless the recipe names the function that waits: your function is called from a
library thread while a Julia thread waits inside a function that C++ declares
`noexcept` and that takes no `std::function` itself (for example a
`wait() noexcept` that blocks until worker threads are done). Julia's
collector cannot run while that call waits, so your function stops at its
first allocation that needs it. A destructor that waits for such a thread hangs
the same way, also when Julia collects the object. Name the function or the
destructor in `[wrap] blocking` ([Functions that wait](@ref)), and it works.

### Making one, holding one, calling one

Each `std::function` type has a struct in the wrapper, named after it. Call
that name with a Julia function to make an object you keep:

```julia
f = M.function_int_int(x -> 3x)       # a std::function<int(int)> that calls the Julia function
M.fnl_apply_ref(f, 2)                 # 6: passed by reference
M.fnl_apply_value(f, 2)               # 6: passed by value, as a copy
```

A function that returns a `std::function` by value returns the C++ object
itself, held like any other object returned by value
([Objects returned by value](@ref)). Call it as you would in C++:

```julia
a = M.fnl_adder(5)                    # std::function<int(int)> adder(int)
a(10)                                 # 15
M.fnl_apply_ref(a, 1)                 # 6

t = M.fnl_twice()                     # const std::function<int(int)>* twice(): one the library owns
t(21)                                 # 42
```

Arguments are converted as they are for any C call. Where the C++ function
takes a `std::string`, pass a Julia string, and a `std::string` it returns is
a `String`:

```julia
add = M.fnl_suffixer("!")             # std::function<std::string(const std::string&)> suffixer(const std::string&)
add("hey")                            # "hey!"
```

Calling an empty `std::function` is a Julia exception, as is any C++ exception
the function throws:

```julia
e = M.fnl_empty()                     # std::function<int(int)> empty() { return {}; }
e(1)                                  # ERROR: C++ exception: bad_function_call: the C++ `function<int (int)>` is empty
```

A `@cfunction` pointer is not taken where a `std::function` is: pass the Julia
function itself.

Two `std::function` types that differ only in how an argument is taken
(`void(std::string&)` and `void(std::string&&)`) have one name in the wrapper.
That name then makes neither and a pointer to one is not called; `wrap` prints
a line naming them. A Julia function still goes wherever either type is a
parameter, and one the library returns by value is held and called as above.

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
