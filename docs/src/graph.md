# CMake projects

An ordinary recipe builds **one** library from a list of files and one set of
flags. Some projects cannot be described that way: their CMake build produces
several libraries that link each other, gives individual files their own
flags, or writes headers before compiling.

For those, add a `[graph]` section. RepliBuild then asks CMake how the project
is built, builds every library that way with its own compiler, and wraps them
as one Julia module with a submodule per library.

[Several libraries](libraries.md) compares this with the other ways of
handling more than one library.

## When to use it

- The project builds **several libraries** and you want each one, with one
  library's types usable in another's functions.
- Files need **their own flags** (`-mavx2` on some files only), or the project
  needs a **generated `config.h`**.
- Source files are **generated** during the build.

Only CMake projects work this way. Projects built with autotools or Meson do
not.

On Linux nothing extra needs installing: RepliBuild brings `cmake` and
`ninja`. On Windows, install the CMake and Ninja packages
([Set up](install.md#Windows)). A C++ library in the project needs the C++
setup as usual.

## The recipe

The smallest one, for a CMake project in the project folder:

```toml
[project]
name = "hello_world"        # the module: julia/HelloWorld.jl

[graph]
source  = "."               # the folder holding CMakeLists.txt
targets = ["world"]         # the CMake target to wrap, plus the libraries it links
```

The CMake project can also be fetched. This recipe builds four libraries of
libwebp from its git repository:

```toml
[project]
name = "libwebp"

[dependencies.libwebp]
type   = "git"
url    = "https://github.com/webmproject/libwebp.git"
tag    = "v1.6.0"
commit = "4fa21912338357f89e4fd51cf2368325b59e9bd9"

[graph]
dependency = "libwebp"                    # the CMake project is that dependency
targets    = ["webpdemux", "libwebpmux"]  # webp and sharpyuv come with them
options    = ["-DBUILD_SHARED_LIBS=ON",
              "-DWEBP_BUILD_CWEBP=OFF", "-DWEBP_BUILD_DWEBP=OFF"]
```

| Key | What to put there |
|:----|:------------------|
| `source` | The folder holding `CMakeLists.txt`. Default `"."`. With `dependency`, a folder inside it. |
| `dependency` | The `[dependencies]` entry that is the CMake project: `git`, `archive` or `local` ([Where the source comes from](dependencies.md)). Its `exclude` is not used; CMake decides which files are compiled. |
| `targets` | The library targets you want, by their CMake names (the first argument of `add_library`). Leave it out for every library in the project. |
| `options` | What you would pass to `cmake` on the command line. Use it to switch off tests, tools and examples, and to ask for shared libraries (`-DBUILD_SHARED_LIBS=ON`) when the project leaves that open. |
| `build_type` | `CMAKE_BUILD_TYPE`. Default `"Release"`. |
| `types` | A table per library, `[graph.types.<target>]`: the C++ templates and header-only functions to compile into it ([below](#Templates-and-header-only-functions)). |
| `project_targets` | Targets of the project's own build to make as well, for files the libraries read when they run: `["move_artifacts"]` in CERN ROOT, which copies its plugin lists and other data into place. `build` has the project's own build system make them and says so; a name that is not a target of the project is an error. |

`discover` does not write a `[graph]` section. Add it by hand.

Then build and wrap as usual:

```julia
RepliBuild.build("replibuild.toml")
RepliBuild.wrap("replibuild.toml")
RepliBuild.info("replibuild.toml")     # lists the libraries and their module names
```

## Which libraries are built

You name the targets you want. Every library those targets link, directly or
through another, is built and wrapped too. In the libwebp recipe, `webpdemux`
and `libwebpmux` both link `webp`, which links `sharpyuv`:

```
sharpyuv ← webp ← libwebpmux
                ← webpdemux
```

All four are built. A library that none of the chosen targets links
(`webpdecoder` here) is not. A program cannot be chosen as a target.

Each library is built as C or as C++ according to its own source files. Static
and object libraries inside the project are folded into the shared libraries
that use them.

## Files the project generates while it builds

Some projects write part of their source during the build: a header copied
into place, a table printed by a script, a source file written by a program
the project compiles first (a code generator). RepliBuild has the project's
own build system run those steps, and compiles the result itself.

When a step runs **one of the project's own programs**, that program is built
by the project's own build system before anything else, with the project's own
compiler settings. `build` says so when it starts:

```
generators: 1 target(s) the generator steps run or read are built by the project's own build system first: mytool
```

- The first build takes as long as that program takes to compile. Later
  builds find it up to date and do not build it again.
- If a step reads one of the project's **libraries** (it names the library
  file, or is declared to depend on it), the project's build system builds
  that library too, for the step. RepliBuild still builds its own copy to
  wrap, so that library is compiled twice.
- Nothing else of the project is built that way.

If the program does not compile, `build` stops with the project's own
compiler output, and nothing is wrapped.

## What you get

```
julia/
├── Libwebp.jl            # the module you load
├── graph.toml            # a list of the libraries and their module names
├── sharpyuv/lib/         # one folder per library: the library file and its wrapper
├── webp/lib/
├── run/                  # the project's build folder, with these libraries in it (Linux)
└── …
```

```julia
include("julia/Libwebp.jl")

W  = Libwebp.Webp
MX = Libwebp.Libwebpmux
W.WebPGetEncoderVersion()
```

**Load the top module, never one library's wrapper by itself.** The libraries
depend on each other and the top module loads them in the right order.

**Files a library reads beside itself.** Some libraries look for data next to
where they are installed: a `share/` folder, plugins, a configuration file.
On Linux the top module loads each library from `julia/run/`, which looks like
the project's own build folder with the wrapped libraries in their usual
places, so such a library finds what the project's build put there. `build`
makes `run/` again each time. If a library was rebuilt and `run/` was not, the
top module stops with an error saying to run `build` again.

**Module names.** The top module is named after the project (or
`[wrap] module_name`). Each library's submodule is the CamelCase of its CMake
target name. A name Julia already uses gets an `R` in front (`Core` becomes
`RCore`). So does a library named like a type its own wrapper has, and the
type keeps its name: Abseil's `status` library is the module `RStatus`, and
its class is `Status`. `info(toml)` prints all of them.

## Types shared between libraries

A C or C++ type that several libraries use is **one** Julia type:

```julia
HelloWorld.World.Vec2  === HelloWorld.Hello.Vec2     # true
HelloWorld.World.Happy === HelloWorld.Hello.Happy    # an enum's values too
```

So a value, a pointer or an object that one library returns can be passed
straight to another library's functions.

Two types count as the same only when they really are:

- Same name in two different namespaces: two types.
- A type declared in a source file, not a header: private to its library.
- The same type with different layouts in two libraries: `wrap` stops with an
  error naming both. It never picks one silently.

## C++ libraries

Each C++ library of the project is wrapped as a C++ library of its own would
be ([Call the wrapper](calling.md)): constructors and member functions a
header defines, calls that leave default arguments out, objects returned by
value that the wrapper holds and ends, `std::string`, `std::vector` and the
other standard types, and thread-local variables.

For a project `gu_fixture` whose library `shapes` has this header:

```cpp
namespace gu {
class Rect {
public:
    explicit Rect(int side);                 // defined in shapes.cpp
    Rect(int w, int h) : w_(w), h_(h) {}     // defined here, used by nothing
    int area() const { return w_ * h_; }     // the same
    int scaled(int k, int extra = 3) const;  // a default argument
private:
    int w_, h_;
};

class Label {                                // has a destructor
public:
    explicit Label(const char *s);
    ~Label();
    int size() const;
private:
    std::string text_;
};

Label make_label(const char *s);             // returns one by value
}
```

```julia
include("julia/GuFixture.jl")

S = GuFixture.Shapes
r = Libc.malloc(S.struct_size(:Rect))
S.gu_Rect_Rect(r, 2, 3)          # a constructor defined in the header
S.gu_Rect_area(r)                # 6: a member defined in the header
S.gu_Rect_scaled(r, 4)           # 27: `extra` takes its default, 3
l = S.gu_make_label("abcd")      # held, and ended when Julia collects it
S.gu_Label_size(l)               # 4
Libc.free(r)
```

A class one library defines is that library's, in every library that uses
it: its constructors and members are called through the module of the
library that defines them (`GuFixture.Shapes` above), never through another
library's module.

## Templates and header-only functions

**How to tell.** Something you can see in a C++ library's headers is not in
its module: a class template (`StatusOr<T>`), a function template
(`StrJoin`), an inline function (`OkStatus()`), or a class that none of the
library's own files uses. Such code is compiled only where something uses it.

Ask for it, in a table named after the CMake target of the library that is to
have it. For a project whose library `box` has this header:

```cpp
namespace gt {
template <class T> class Box {
public:
    explicit Box(T v);
    T get() const;
};
template <class T> T twice(T v) { return v + v; }
inline int answer() { return 42; }
class Marker { /* used by none of box's files */ };
}
```

```toml
[graph]
source  = "."
targets = ["crate"]                       # crate links box
options = ["-DCMAKE_CXX_COMPILER=clang++",
           "-DCMAKE_CXX_FLAGS=-fstandalone-debug"]     # for records, see below

[graph.types.box]
template_headers = ["box.h"]
templates        = ["gt::Box<int>"]
instantiate      = ["gt::twice<double>", "gt::answer"]
records          = ["gt::Marker"]
```

```julia
B = GtFixture.RBox                        # box's module: Julia has a Box already
b = Ref{B.Box_int}()
B.gt_Box_int_Box(b, 5)
B.gt_Box_int_get(b)                       # 5
B.gt_twice_double(2.25)                   # 4.5
B.gt_answer()                             # 42
```

The four keys are those of a recipe for one library, and mean the same:

| Key | What to put there |
|:----|:------------------|
| `template_headers` | The headers the other three need, written as in an `#include`. |
| `templates` | Types made from a template, all their member functions included: [C++ templates and containers](toml.md#C-templates-and-containers). |
| `instantiate` | Functions: [C++ functions only the headers define](toml.md#C-functions-only-the-headers-define). |
| `records` | Classes no source file mentions: [Types declared only in headers](toml.md#Types-declared-only-in-headers). When `build` warns that one has no definition, add the two `options` above. (The flag is clang's, and CMake tries it with its own compiler while it configures.) |

- **A C library** takes `records` and `template_headers`; the other two are for
  C++.
- **Which library.** Any library this recipe builds, whether you named it
  in `targets` or it came along. The headers are looked up in the include
  folders CMake gives that library, and compiled with its flags. For a target
  that is only headers (`add_library(x INTERFACE)`), use a library that
  includes them.
- **Put an entry in the library others link**, not in each of them. A type
  one library has is the same Julia type in the libraries that link it. A
  function two libraries ask for is in the module of the one that loads
  first, and `wrap` says so for the other.
- A table for a name that is not such a library stops `build` before anything
  is compiled: an unknown target, a static library folded into another, C++
  entries for a C library. An entry that does not compile stops `build` too, and the message
  names the table and the entry.
- A `[types]` section with entries is an error in a graph project, since it
  does not say which library they are for.

## Rebuilding and registering

- Unchanged files are not recompiled and unchanged libraries are not linked
  again. CMake's configure step runs on every `build`.
- `clean(toml)` removes everything built and keeps a fetched project.
  `clean(toml; deps = true)` deletes the fetched project too.
- `register(toml)` registers the whole project as one, and `use(name)` returns
  the top module ([Load it anywhere](use.md)).

## Limits

- **The other recipe keys do not apply.** `[compile]`, and the `[wrap]` keys
  for macros, variadic functions, renames and exclusions, are not used in a
  graph project: flags come from CMake, and each library is wrapped as it is.
  A macro, or a C library's `static inline` function, therefore has no Julia
  function; call the exported function it forwards to. Templates and inline
  functions of a C++ library have
  [a table of their own](#Templates-and-header-only-functions), in place of
  `[types]`. `[link] optimization_level` does apply.
- **Types are shared within one project**, not between two separately wrapped
  projects.
