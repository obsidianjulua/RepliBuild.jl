# Changelog

The full, dated history is
[`CHANGELOG.md`](https://github.com/obsidianjulua/RepliBuild.jl/blob/main/CHANGELOG.md)
in the repository. This page is what a user upgrading should know.

This manual is built from `main`. `Pkg.add("RepliBuild")` installs the newest
registered release, which can be older than what is described here;
`pkgversion(RepliBuild)` says which version you have.

## After any upgrade

- **Generator fixes** reach a wrapper when it is generated again. Run
  `wrap(toml)` for a wrapper you `include`; a wrapper written by an older
  RepliBuild warns when it loads. Packages loaded through `use()` are re-wrapped
  by themselves, because its cache key includes RepliBuild's version.
- **Fixes in what `build` extracts** (the metadata) need a rebuild as well, and
  a build whose inputs did not change is skipped — by `use()` too. Run
  `build(toml; clean=true)` before `wrap`, or delete
  `.replibuild_cache/project_hash` and run `build(toml)`, which keeps the
  compiled IR. For a registered package, call `use(name; force_rebuild=true)`
  once. The notes below say when a release has such fixes.
- **On Windows**, build the JLCS dialect again: the new version lives in a new
  folder ([Set up](install.md#Building-libJLCS-yourself)).

## v5.1.0 (2026-12-31)

**For Julia 1.13 and 1.14, on Linux x86-64. C++ containers, views, streams,
pairs, tuples, complex numbers and wide strings cross as Julia values. The
members of a live C++ object are read and written from Julia, a class's
virtual functions can be written in Julia, and a caught C++ exception
carries its class and the thrown object. Three kinds of call that read
freed memory or the wrong object with no error are now right or refused. A
rebuild no longer takes a working package away while it runs.** After
upgrading, rebuild every C++ project and generate its wrapper again. Some
C++ functions then return a different Julia type: read "Return types and
calls that change" below before running old code against a new wrapper.

- **Calls that were wrong, and are now right or refused:**
  - **A C++ function that returns a reference into one of its arguments**
    (`const std::string& pick(const std::string& a, …)`, a `const&` to a
    vector, map or `std::array` argument): Julia read the result after the
    temporary made for the argument had ended. The text or the elements
    were freed memory, with no error. The result is read before anything
    made for the call ends.
  - **A C function that returns a `char*` into a string argument**
    (`strchr`, `strstr`, `strcpy`): with a large string the read could
    crash. The argument is held until the result is a Julia `String`.
  - **An object of one class passed where C++ takes another** was read as
    the other class (simdjson's `iterate(std::string&)` ran on a
    `padded_string`). An owning object, or a `Ref` of another struct, is
    now an `ArgumentError` that names both classes. A raw `Ptr` still
    passes as it is: it is the caller's word. An object of a derived class
    passes at its base's part, a second base included.
  - **A `Ref` of a held container at a by-value parameter** was read as the
    container itself: a wrong value with no error.
  - **A returned `std::vector<std::unique_ptr<T>>`**, or any container C++
    cannot copy, was never ended and leaked. Julia holds it and ends it
    once.
  - **An array of a struct aligned to 16 bytes or more** could not be read
    by Base: `reinterpret(UInt8, v)` was a `MethodError`, and above 16
    bytes `write`, `read!` and `unsafe_copyto!` could be an
    `ArgumentError`.
- **C++ standard types cross as Julia values.** None of these needs a line
  in `replibuild.toml`; each reaches a package on a rebuild.
  - **Maps, sets, lists, optionals and variants**
    ([Maps, sets, lists and optionals](std-types.md#Maps,-sets,-lists-and-optionals)).
    A `std::map` is a `Dict`, a `std::set` a `Set`, a `std::list` or
    `std::deque` a `Vector`, a `std::optional` its value or `nothing`, a
    `std::variant` the value it holds; nested to any depth, as a parameter
    by value or by reference, as an out-parameter that is written back, and
    as a return. A library's own container class crosses the same way where
    it can be built from its elements. A `std::vector` of class objects is
    a `Vector` of held objects, and an enum element is the wrapper's enum.
  - **`std::vector<bool>`** takes a `Vector{Bool}` or a `BitVector`, comes
    back as one, and is written back as an out-parameter
    ([Vectors of bool](std-types.md#Vectors-of-bool)).
  - **`std::span` and other views of elements** take a Julia vector and
    come back as one
    ([std::span and other views of elements](std-types.md#std::span-and-other-views-of-elements)).
    A vector of exactly the element type is viewed where it is; any other
    is converted for the call. A view the library writes through takes only
    a `Vector`, a `Memory` or a contiguous view of one.
  - **`std::initializer_list<T>`** takes a vector or a tuple
    ([std::initializer_list](std-types.md#std::initializer_list)).
  - **`std::pair` and `std::tuple`** take a `Pair` or a `Tuple`
    (`pair_sum(3 => 2.5)`), and the struct that comes back converts with
    `convert(Pair, p)` and `convert(Tuple, t)`
    ([std::pair and std::tuple](std-types.md#std::pair-and-std::tuple)).
  - **`std::complex`** takes a Julia complex number, by value, by reference
    and as the element of a vector, list or span
    ([std::complex](std-types.md#std::complex)).
  - **Streams.** A `std::ostream&` takes any `IO`, written when the call
    returns; a `std::istream&` takes an `IO`, a `String` or bytes. For a
    stream the library keeps, the module has `std_ostringstream()` and
    `std_istringstream(text)`
    ([std::ostream and std::istream](std-types.md#std::ostream-and-std::istream)).
  - **Text.** A returned `std::string_view` is a `String`. A
    `std::filesystem::path` takes and returns a `String`. `std::wstring`,
    `std::u8string`, `std::u16string` and `std::u32string` cross as Julia
    strings both ways. A vector, span or list of string views takes a
    vector of strings. A `std::string&` the function writes takes a `Ref`
    of a string: `r = Ref("abc"); append(r, "x"); r[]`
    ([Paths, wide strings and other text](std-types.md#Paths,-wide-strings-and-other-text)).
  - **A `float` or `double` parameter takes any real number**: `f(1)`,
    `f(1//3)`, `f(pi)`. Beside an integer overload it takes every real but
    an integer. This one comes with `wrap` alone.
  - **A smart pointer passes where C++ takes a reference to its object**
    (`T&`, `const T&`).
- **Read and change a live C++ object**
  ([Members of an object](std-types.md#Members-of-an-object)).
  `RepliBuild.member(x, :name)` reads a member where the object is, as a
  Julia value: text, a vector, a `Dict`, an atomic's value, a smart
  pointer's object. `RepliBuild.setmember!(x, :name, value)` writes it, and
  C++ does the assignment. `RepliBuild.memberptr(x, :name)` is the member's
  address, typed, for passing to the library's own functions.
  `RepliBuild.elements(x)` reads a container in place, with no copy, as an
  `AbstractVector`, `AbstractDict` or `AbstractSet`
  ([Reading a container where it is](std-types.md#Reading-a-container-where-it-is)).
  The module has a maker for each container type it carries
  (`std_vector_int(x)`), for a container the library keeps.
- **Implement a class's virtual functions in Julia**
  ([Implement a class's virtual functions](calling.md#Implement-a-class's-virtual-functions)).
  `ManagedShape(args...; area = () -> 2.0)` makes an object whose virtual
  functions are Julia functions, for any class of the library a subclass
  can be compiled for. The class's own version of a function is
  `<Class>_<f>_base`. `RepliBuild.shared(x)` gives such an object to a
  `std::shared_ptr`. An error in the Julia function comes back as that
  error from the call that reached it.
- **A caught C++ exception has its class and its object**
  ([Exceptions](calling.md#Exceptions)). `e.message` is `what()`, as
  before; `e.type` is the class's C++ name;
  `RepliBuild.exception_object(e, T)` is the thrown object as a class of
  the wrapper, so the library's own functions can be called on it.
- **More of a C++ library is callable:**
  - A member function with a ref-qualifier (`value() &`, `value() &&`).
  - One member of a class template that does not compile for its arguments
    no longer stops the build: it is left out with the compiler's message,
    and the rest of the class is wrapped (Eigen's `Matrix`, simdjson's
    `simdjson_result`).
  - A class declared only in the library's source file is found through a
    header the recipe names that also declares it.
  - One default-argument call, one `new` or one header that does not
    compile no longer costs a library every function the build compiles
    from its headers (spdlog had none of them before).
  - Overloads that take containers are told apart by what the containers
    hold.
- **A rebuild keeps the package working.** A package that has a wrapper
  keeps it through a rebuild: the new library and wrapper are written
  beside the old ones and replace them together when `wrap` finishes. A
  build or wrap that fails leaves the old set untouched. After `build`
  alone the new library waits for `wrap`, and `build` and `info` print
  where it is. `REPLIBUILD_REBUILD=inplace` in the environment gives the
  old behaviour, for a script that reads the library straight after
  `build`.
- **A new `libJLCS`, 4.0.0.** On Linux it is downloaded the first time it
  is needed; with a local build, build it again
  ([Set up](install.md#Building-libJLCS-yourself)). **A package with
  `aot_thunks = true` keeps working across the change:** its compiled call
  stubs were made for the previous library and are not used, so the wrapper
  compiles them each time it loads, which is slower, and warns once. Wrap
  the package again to make loading fast. One whose folder has no
  `compilation_metadata.json` beside its library does not load until it is
  wrapped again.
- **RepliBuild loads after any other package, on Julia 1.13.** On a fresh
  install, `using SparseArrays` (or Enzyme, Flux, or anything else that
  loads Julia's compiler support libraries) before `using RepliBuild` stopped
  with `InitError: Cached host platform … != live host platform`; loading
  RepliBuild first worked. The cause is in Julia 1.13 itself
  ([JuliaLang/julia#63967](https://github.com/JuliaLang/julia/issues/63967))
  and shows through a newer build of the tools package RepliBuild uses for
  `readelf` and `nm`. This release stays on the build before it. It affects
  5.0.0 too: if you meet it there, update, or load RepliBuild first.
- **New and changed `replibuild.toml` keys:**
  - **`[graph.types.<target>]`** (new) carries `templates`,
    `template_headers`, `records` and `instantiate` for one library of a
    CMake project, with the meaning they have under `[types]` in a plain
    recipe ([Templates and header-only functions](graph.md#Templates-and-header-only-functions)).
  - **A top-level `[types]` with entries in a `[graph]` recipe is an
    error.** Before, `templates` and `records` there were ignored without
    a word. Move the entries to the library's own
    `[graph.types.<target>]` table.
  - **`[types] instantiate`** also takes a constructor template's instance,
    written `ns::C::C(params)`, a function declared as a friend inside its
    class, written as a function of its namespace, and a ref-qualifier
    after a parameter list
    ([C++ functions only the headers define](toml.md#C++-functions-only-the-headers-define)).
  - **`[link] enable_lto`** defaults to `false` for C, as it did for C++. A
    C recipe without the line is a plain-call wrapper after a rebuild.
- **Return types and calls that change.** Each line says what old code
  meets, and where the old form is.
  - A function that returned a map, set, list, optional or variant as a
    handle or as bytes returns the Julia collection or value. The C++
    object is under `<name>_held` for a by-value return and `<name>_ptr`
    for a `const&` one.
  - A function that returned a `std::string_view` struct returns a
    `String`; the struct is under `<name>_struct`, or `<name>_ptr` for a
    `const&`. Code that read the struct's pointer and length by hand reads
    the `String`.
  - A function that returned a `std::span` returns a `Vector` copy; the
    view is under `<name>_struct`.
  - A wide string, a path, a vector of views or a `std::vector<bool>` that
    came back as a handle or an address comes back as the Julia value, with
    the object under `<name>_held` or `<name>_ptr`.
  - `RepliBuild.member` on a vector member returns a `Vector` where it
    returned the member's bytes. On a member that is a container C++ cannot
    copy it is an error that names `RepliBuild.elements`.
  - `CxxException` has the fields `type` and `object` beside `message`, and
    prints as `C++ exception: <class>: <what>`.
  - An owning object of another class at a pointer, reference or `this`
    position is an `ArgumentError`. C++'s implicit conversions are not
    made: build the converted object and pass that.
  - Of a member function declared for both `&` and `&&` objects, the
    wrapper calls the one for an object that is not a temporary.
  - A class with virtual functions gets a different `Managed` type after a
    rebuild: it takes the keyword arguments above, and has one more field.
  - A string object (`std_string(text)`) goes to `f(std::string&)` where
    that stands beside `f(const std::string&)`; a Julia string goes to the
    `const&` one, as before.
- **After updating:**
  - Rebuild each C++ project, then wrap it: nearly everything above is
    decided when the library is built. `wrap(toml)` alone brings the
    real-number parameters, the refusal of another class's object, the
    order in which a returned reference or `char*` is read, and the
    container overloads.
  - A C project needs `wrap(toml)` alone, for the `char*` returns.
  - Wrap a package with `aot_thunks = true` again, to load it fast.
  - Check a `[graph]` recipe for a top-level `[types]` table.
  - Check your callers against "Return types and calls that change".

## v5.0.0 (2026-12-20)

**For Julia 1.13 and 1.14, on Linux x86-64. Calls that gave a wrong value or
ran the wrong C++ function with no error are now right or refused. A C++
object returned by value is the object itself, and a class can be made from
Julia with `new`. `std::string`, `std::vector`, `std::array` and
`std::function` cross as Julia strings, vectors, tuples and functions. A
CMake project that compiles its own code generators can be wrapped, and no
name in a library can stop its wrapper from loading.** After upgrading,
generate every wrapper again; rebuild a C++ project as well. Some C++
functions then return a different Julia type: read "Wrapper names, return
types and arguments that change" below before running old code against a
new wrapper.

- **Calls that were wrong, and are now right or refused:**
  - **A small C struct with a gap beside a `float` or `double`**, such as
    `struct { float a; double b; }`, passed or returned by value on Linux
    x86-64: the function got wrong numbers, with no error. It is passed
    correctly now. Such a struct loses the `_pad_0` field the wrapper used to
    write for the gap, so `fd(1.5f0, 2.5)` builds it from its members alone.
    Where Julia cannot make the gap by itself (a struct that ends in an
    unnamed bitfield, or one declared with a larger alignment), and for a
    `union` whose floating-point member decides how it is passed, the call is
    an error that says why.
  - **The same struct through a C++ function marked `noexcept`** returned
    wrong numbers (`0.0` for `17.5`). **A variadic C++ function that takes or
    returns a struct by value** read its arguments from the wrong places and
    could crash; it is refused now, with the reason.
  - **A struct that ends in an unnamed bitfield, or a small struct declared
    with a larger alignment, passed by value to a C++ function** made the
    call write past its own stack space. The caller crashed on some machines
    and not on others.
  - **Reading a member of a C++ struct that holds a union or bitfields** gave
    garbage from inside a function, and the right value at the REPL (box2d's
    `b2ClipVertex.v`).
  - **`std::vector<bool>` returned by value** overran its buffer, and a
    **`std::unique_ptr<T[]>` returned by value** came back as garbage.
  - **A `thread_local` global** was the first calling thread's copy on every
    thread. Each thread now reads its own. A `thread_local` static member of
    a class is an error that says so.
  - **A C++ struct with a member typed by a library struct or enum named like
    a Julia type** (`NTuple`, `Ptr`) had the wrong size.
  - **A struct the library aligns to 16 bytes or more** could reach the
    library at an address its aligned stores crash on. That is xxHash's
    `XXH3_state_t` (aligned to 64), a SIMD type such as Jolt's `Vec3` or
    box2d3's `b2Vec2W`, an `alignas(16)` struct, or a struct holding a
    `long double`, when it is a field of a struct of your own; one aligned
    above 16 also as an array element. An address that is not aligned is now
    an `ArgumentError` before the library runs. For a struct aligned above
    16, `Ref(x)`, `Ref{T}()` and `Ref{T}(x)` are storage at its alignment
    ([Structs](calling.md#Structs)).
  - **A library that installs its own signal handlers when it is opened**
    (CERN ROOT's `libCore`) ended the process at Julia's first garbage
    collection on more than one thread, or at exit. On Linux, Julia's
    handlers are put back once the library is open, with one warning per
    library that names the signals. A handler a library installs later,
    inside a call, is not covered.
  - **In a C wrapper:** a variadic argument listed as `"Any"` in
    `[wrap.varargs]` passed the address of the Julia object, not its value:
    lua's `lua_pushfstring` with `%p` printed a heap address. `"Any"` is
    refused there now (see the keys below). An enum that only a header
    declares read a negative value as unsigned: `4294967295` for `-1`.
- **C++ calls that ran the wrong function, or read the wrong object:**
  - **A method declared for `const` objects and for others**
    (`Cell& at(int)` beside `const Cell& at(int) const`): the wrapper called
    the `const` one. Where the other one adds a missing entry, as
    `operator[]` does on a map-like class, the call from Julia never added
    it: on yaml-cpp `m[1] = 5` raised, and on nlohmann/json a missing key
    aborted. The wrapper now calls the one that is not `const`, as C++ does
    for an object that can be changed. The `const` one is still called where
    it gives Julia more than the other: a number, a `String` or a vector
    where the other gives a struct or an address, or a struct where the
    other gives an address
    ([Overloads and default arguments](calling.md#Overloads-and-default-arguments)).
  - **Two C++ names that differ only in underscores**, such as `flush()` and
    `flush_()`, shared one Julia name, and with the same parameters the
    wrapper called the helper (11 pairs in spdlog). Each has a name of its
    own now.
  - **An untyped pointer to an object** (`Ptr{Cvoid}`), passed as a method's
    object, went to a static function of the same name that takes a
    `std::string` at that position (POCO's `match`). It goes to the member
    function now.
  - **Two overloads that take different C++ types Julia holds the same way**
    (tinygltf's `Value(const Array&)` beside `Value(const Object&)`) were
    one Julia method, which called one of them for both. Neither is called
    now: the method raises an error naming both, until `[wrap.rename]` gives
    one a name of its own.
  - **Members of different classes given one name with `[wrap.rename]`**
    were one method, which ran one class's member on every class's objects.
    Each now takes its own class's object, or an object of a class derived
    from it. Where the types cannot tell two of them apart, none is bound
    and the method says so.
  - **A call that leaves arguments out** was offered wherever it compiled,
    also where the function has no default arguments and a different
    overload took the shorter call by a conversion: the shorter form of
    Imath's `half(FromBitsTag, unsigned short)` ran `half(float)`. A shorter
    call is now offered only where it calls its own function.
  - **A virtual method that takes or returns a class by value**
    (`virtual std::string name() const`) ran the base class's version on an
    object of a derived class. It now runs the version of the object's own
    class, and a pure virtual method of that shape is a call where it was
    refused. Where that cannot be done, `wrap` and the function's docstring
    say that the call is not virtual.
  - **A smart pointer Julia holds**, passed where C++ takes the object it
    points at, was accepted, and the function read the smart pointer's own
    bytes as the object. It now passes as that object (below).
  - **A parameter declared `X*&`**, a reference to a pointer, refused the
    right argument and read an object given there as a pointer. It takes a
    `Ref` of a pointer now.
  - **A function with a lambda or a local class in its body** could be
    wrapped without its parameters: they were named `arg1`, `arg2`, and a
    struct taken by value was typed `Any`. In seven of the Hub's C++
    libraries that was 59 functions, and the parameter names of 149 more.
  - **Reading a member of a class with virtual methods that the wrapper
    keeps as bytes** raised `UndefVarError` (concurrencpp, llama.cpp).
  - **A Julia string given to a function that keeps it** was freed when the
    call returned, and the function was left with freed memory. Where the
    class marks such a function, a Julia string is refused now, and
    `std_string` makes one that lasts (below).
  - **C++ objects that were never freed:** everything returned by value from
    a library with a class whose inline members are defined in a second
    header (yaml-cpp's `Node`); an instance of a library's class template
    listed in `[types] templates`, returned by value; and a `std::string`
    with its own allocator, returned by value.
- **C++ libraries whose wrapper was refused, or did not load:**
  - a class with a member function and a static function of one name
    (CERN ROOT's `TDataType::GetTypeName`). Both are callable now (below);
  - a class derived from a base with the same short name
    (`nlohmann::detail::exception`, derived from `std::exception`);
  - a function that returns a `std::vector` iterator by value. It returns
    the wrapper's struct for the iterator, which can be passed back to the
    library;
  - a parameter `X*&` whose `X` is declared inside a class (ReactPhysics3D);
  - a variadic member function of a class template (the constructor of
    ROOT's `TVectorT<double>`);
  - a library's own class template listed in `[types] templates`: every
    call of that library that goes through a call stub failed with "JIT not
    initialized".
- **A C++ object returned by value is the object.** After a rebuild, a
  function that returns a `std::vector`, a `std::map`, a smart pointer or a
  class with a destructor by value gives Julia the object where C++ built it,
  and its destructor runs when Julia collects it, or at once with
  `RepliBuild.release!(x)`. It used to give the object's bytes: a `std::map`
  or `std::list` was not valid in Julia's hands, and nothing was ever freed.
  `x[]` is the bytes such a call used to return. Passed to a parameter that
  takes one by value, the object is copied as C++ copies it; one C++ cannot
  copy is moved, and using it afterwards is an error; `RepliBuild.move(x)`
  hands it over without a copy
  ([Objects returned by value](std-types.md#Objects-returned-by-value)). A
  `std::vector` of plain data is now copied into a Julia `Vector` instead,
  and the object is under the function's name with `_held` (below).
- **C++ standard types cross as Julia values.** None of these needs a
  recipe key.
  - **`std::function`.** A function that takes one by value, by `const&` or
    by `&&` takes a Julia function, a closure or anything callable. The
    library may keep it and call it later: it lives as long as any C++ copy
    of it does. An error your function throws comes back out of the call as
    the error it was, or is kept where C++ cannot throw (a `noexcept`
    function, a thread of the library's own). A `std::function` that a
    library returns by value, refused until now, is held by Julia and called
    like a function, `a(10)`, and so is one behind a pointer. Calling an
    empty one is a Julia exception, not the end of the process.
    `M.<type name>(f)` makes one to keep. The call carries numbers, enums,
    pointers and references, and a `std::string` in it is a Julia `String`
    on both sides. A signature with any other class by value, or a
    `long double`, is refused by name. Two `std::function` types that differ
    only in a `&` have one name in the wrapper; that name makes neither, and
    `wrap` says so ([std::function](std-types.md#std::function)).
  - **`std::string_view`.** A parameter declared `std::string_view`, by
    value or by `const&`, takes a Julia `String`. So does a library's own
    view type, such as `fmt::string_view`. Nothing is copied, and a NUL
    inside the string is a character. Beside a `const char*` or
    `std::string` overload of the same name the string goes there, as before
    ([std::string_view](std-types.md#std::string_view)).
  - **A string with its own allocator** (a `std::basic_string` whose
    allocator is the library's) takes and returns a Julia `String`.
  - **A function returning `const std::string&`** returns a Julia `String`,
    a copy of the library's string as it is at the call
    ([A string the library keeps](std-types.md#A-string-the-library-keeps)).
  - **A `std::string` member of a struct** reads as a `String`: `o.name` on
    an object Julia holds, and `RepliBuild.member(x, :a, :b)` for C++'s
    `x.a.b` through a pointer the library returned or a struct inside a
    struct. The `first` of a `std::pair` reads the same way. A struct copied
    out of C++ still holds the string's bytes. Wide strings, arrays of
    strings and pointers to strings are not read
    ([A string inside a struct](std-types.md#A-string-inside-a-struct)).
  - **A string the function keeps.** Where a class deletes the overload that
    takes a temporary (`void hold(const std::string&&) = delete;`), a Julia
    string is an `ArgumentError`. `M.std_string(text)` makes a `std::string`
    that lives until Julia releases it. It passes as the object itself at
    `const std::string&` and at `std::string&`, and is copied where the
    string is taken by value
    ([A string the function keeps](std-types.md#A-string-the-function-keeps)).
  - **`std::string` under `-Xclang -fno-use-ctor-homing`.** A library built
    with that flag had no `std::string` crossing as text. It has now.
  - **`std::vector`.** A parameter declared `std::vector<T>`,
    `const std::vector<T>&` or `std::vector<T>&&` takes a Julia vector, and
    a function returning `std::vector<T>` or `const std::vector<T>&` returns
    a Julia `Vector`. `T` is a number, an enum, a pointer, a plain struct of
    the library, another such vector, or a `std::string`. The elements are
    copied each way. A parameter declared `std::vector<T>&`, which the
    function fills or changes, takes a Julia `Vector`: when the call returns,
    that vector is resized and holds what the function left, and if the call
    throws it is unchanged. A range or a view there is an error that says to
    `collect` it, and so is one Julia vector at two such parameters of one
    call. A C++ vector object still passes and is written in place. Two
    overloads that differ only in what their vector holds are told apart by
    the Julia vector's element type. `std::vector<bool>`, a vector of what
    is not plain data, and a pointer to a vector are what they were
    ([std::vector](std-types.md#std::vector)).
  - **`std::array`.** A parameter declared `std::array<T, N>`, by value, by
    `const&` or by `&&`, takes a tuple of `N` elements or a `Ref` of one. An
    element that does not fit is an `InexactError` before any C++ runs. One
    the function writes takes a `Ref{NTuple{N, T}}`, written in place. A
    function returning a `std::array` returns the tuple. A
    `std::vector<std::array<T, N>>` is a `Vector{NTuple{N, T}}`, taken,
    filled and returned: earcut's polygon argument takes
    `[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]`. A `std::array` taken only by
    reference had no usable Julia argument before
    ([std::array](std-types.md#std::array)).
- **Make a C++ object from Julia with `new`.** For a class that is not plain
  data, `ManagedX(args...)` makes the object with C++ `new`, through the
  class's own `operator new`, and owns it. The object is deleted once: by
  `RepliBuild.release!(x)`, or when Julia collects it. A class that is plain
  data stays a Julia value
  ([Make an object with `new`](calling.md#Make-an-object-with-new)).
- **A smart pointer passes as the object it points at.** A
  `std::shared_ptr<T>` or `std::unique_ptr<T>` that Julia holds passes as
  the object of a `T` method, at a `T*` or a `T&`, and at a base class that
  `T` begins with. `RepliBuild.pointee(x)` gives the object's address, typed.
  An object Julia holds, given where the function takes a pointer to a
  different struct, is an `ArgumentError`
  ([Objects returned by value](std-types.md#Objects-returned-by-value)).
- **A reference to a base class takes an object of a derived class.** A
  `const Base&` parameter refused a pointer to a derived object, a `Ref` of
  one, and a derived object that Julia holds or owns, although a `Base*`
  parameter and a method's object took them. It takes them now, checked when
  you call. A base that is not at the start of the object is found by the
  wrapper; for a virtual base the error names the `<Derived>_as_<Base>`
  function to call. Those functions take the object in every form you hold
  it, one a function returned by value included
  ([What a pointer argument accepts](calling.md#What-a-pointer-argument-accepts)).
- **A member function and a static function of one name are both callable**,
  as two methods of one Julia function: `name(object)` calls the member and
  `name(kInt)` the static function. Where the static function takes a
  pointer to the class itself, or a `void*`, nothing tells its argument from
  an object: there is one method, and `wrap` names the function that is not
  reachable. A static member function can also be called with its default
  arguments left out (`TFile::Open(path)`).
- **A `String` where one overload takes `const char*` and another
  `std::string`** (jsoncpp's and tinygltf's `Value`, POCO's `File`, yaml-cpp's
  `Emitter <<`) was a `MethodError` that called the two ambiguous, wherever
  another overload, such as one taking an enum, stood beside them. It goes
  to the `std::string` one now, as it already did where nothing else stood
  beside them, so it arrives whole, zero bytes included. A `Cstring` or a
  byte vector still calls the `const char*` one
  ([Overloads and default arguments](calling.md#Overloads-and-default-arguments)).
- **More of a C++ library is callable:**
  - member functions defined `inline` in another header than their class
    (yaml-cpp's `Node`). Where the build cannot tell which header that is,
    it says to name the header in `[wrap] shim_headers`;
  - inline member functions that return a `std::string` (73 in POCO, 10 in
    reactphysics3d, 9 in yaml-cpp, 3 in simdjson);
  - a function with a function template of the same name beside it;
  - constructors marked `always_inline` (reactphysics3d's 17 math
    constructors), and the inline constructors of a class template whose
    argument is an enumerator (360 constructors in Boost.Multiprecision).
    An instance of a class template made with `new` also has its owning
    `Managed` type, which none had;
  - the constructor of a `final` class that overrides every pure virtual
    method, which was refused as abstract (concurrencpp's
    `manual_executor`);
  - templates constrained with `enable_if`, which were named by their raw
    symbol (Imath's `Vec3<T>::length`), and their member functions that
    nothing in the library used;
  - a function whose return type is `void` through a typedef, an alias or
    `enable_if` (77 in Boost.Multiprecision);
  - a function that takes or returns by value a struct with a base or a
    member templated on a `const` type (35 in Eigen), or a struct holding an
    enum that is only declared (45 in Abseil);
  - a function that takes by value a class whose copy constructor the
    library never compiled. The wrapper makes the copy, and frees it after
    the call;
  - the rest of a library's header-defined constructors and methods, when
    one of them calls something that is defined nowhere. That one is
    skipped, with the missing name; it used to cost the library all of them
    (ROOT's MathCore).
- **Two types with one name are two types.** Where two classes each declare
  a type or an enum of the same name (`sn::Directory::Context` and
  `sn::Pad::Context`), the wrapper had one type for both, a function passing
  either by value was refused, and one enum's values were missing. Each is
  now a type of its own, named with its namespace and class in front
  (`sn_Directory_Context`, `sn_Pad_Context`), and each enum has all its
  values. The short name still works: it names the type it named before. The
  values of an unnamed `enum { … }` declared inside a class are constants
  with the class in front (`Directory_kMaxDepth`), and under their own name
  too where every class gives that name one value. Two types of one name
  that nothing tells apart (two C files that each define a `struct state`,
  two unnamed namespaces) still cannot be passed by value, and the call says
  why ([Two types with one name](calling.md#Two-types-with-one-name)).
- **A Julia string is refused where a function may write into it.** A
  parameter declared `char *` (not `const char *`) no longer takes a
  `String`, a `SubString`, a `Symbol` or `codeunits(s)`: the function could
  change a string Julia treats as constant, and `upcase("abc")` changed that
  literal for every later call. Pass a byte buffer,
  `buf = Vector{UInt8}("text\0")`, and read it back with
  `GC.@preserve buf unsafe_string(pointer(buf))`. A `const char *` takes a
  `String` as before ([Strings](calling.md#Strings)).
- **C wrappers:**
  - A parameter whose type is a bit-flag enum takes any integer that fits.
    libvterm's `vterm_keyboard_key(vt, KEY_ENTER, 0)` was a `MethodError`.
  - The values of an enum with no name (`enum { A, B };`) are constants in
    the module, each a `Cint` unless a value of its enum does not fit one.
    They are read from the project's own headers. libvterm's 16
    `VTERM_PROP_*`, `VTERM_UNDERLINE_*` and `VTERM_BASELINE_*` constants
    were missing. A name the module already uses is left out, and `wrap`
    says which ([Enums](calling.md#Enums)).
  - `member_offset` and `STRUCT_OFFSETS` know a member by the name the
    struct's field has (`type_`) as well as by its C name (`type`), in C and
    in C++ wrappers ([Sizes and offsets](calling.md#Sizes-and-offsets)).
- **Names in a library can no longer break its wrapper.** A parameter named
  `ccall`, `Base`, `Ptr` or `_`, an enumerator named `ccall` or `Union`, a
  struct named `Tuple`, an enum named `quote`, a member named `baremodule`:
  each gave a module that did not load, or a function that failed when
  called. Such a parameter gets a `_`, such a type `c_` in front, such an
  enumerator its enum's name in front, and `wrap` prints each move. Wrapper
  names that change:
  - A function named like a struct, with as many parameters as the struct
    has fields, is `name_`, and `name(a, b)` builds the struct. `pair(1, 2)`
    used to call the function and `pair(Cint(1), Cint(2))` built the struct.
  - A C enum type takes the name the functions that use it already spelled,
    and keeps its old one as well. In the Hub's packages that is four types:
    curl's `__socket_type` is also `_socket_type`, miniaudio's
    `ma_dr_wav__metadata_parser_stage` and raylib's
    `drwav__metadata_parser_stage` also exist without the doubled underscore,
    and sundials' `SUNErrCode_` is also `SUNErrCode`. Their values keep their
    names.
  - A struct or enum named like one of Julia's number types (`Float64`,
    `Int32`, `Bool`) is `c_Float64`. Under its own name, a struct that held
    one had the wrong size and its later members the wrong offsets. One Hub
    package has such a type: Bullet's convex-hull code has a class named
    `Int128`. After a re-wrap it is `c_Int128`, its functions carry the new
    name (`btConvexHullInternal_c_Int128_mul`), the old names are gone, and
    `Rational128`, which holds two of them, is a struct with fields where it
    was bytes.
- **New and changed `replibuild.toml` keys:**
  - **`[types] instantiate`** names C++ functions that exist only in
    headers, so that the build compiles them into the library and the
    wrapper has them: an instance of a function template, a member of a
    class template's instance, an inline function nothing in the library
    calls. Each entry is one C++ spelling, with the parameter list where the
    name is several overloads. An entry that cannot be compiled is a build
    error naming it. A header-only library such as Boost.Math no longer
    needs a hand-written file of explicit instantiations. A function in
    namespace `std` can be an entry (`std::make_shared<T, A...>`), and so
    can one whose type names `std::string`, or one with a function template
    of the same name beside it. An entry the wrapper ends up not calling is
    named in the output of `build` or `wrap`
    ([C++ functions only the headers define](toml.md#C-functions-only-the-headers-define)).
  - **`[compile] header_sources`** lists headers that define functions and
    are meant to be compiled by one file, when none of the library's own
    files is that file (Clipper2's `clipper.export.h`). The build compiles
    them once, in the order listed, and such a library no longer needs a
    hand-written file of `#include`s. Listing one of them in
    `[wrap] shim_headers` or `[types] template_headers` as well is an error
    ([A header that defines functions](header-only.md#A-header-that-defines-functions)).
  - **`[graph] project_targets`** names targets of a CMake project's own
    build for `build` to have made as well, when they make files the
    libraries read as they run. CERN ROOT's `move_artifacts` is one: it
    copies the plugin lists into place. `build` says which targets the
    project's build system makes, and a name that is not a target of the
    project is an error ([`[graph]`](config.md#[graph])).
  - **`"Any"` is refused in `[wrap.varargs]`.** It passed the Julia object's
    address, not a value. Write `"Ptr{Cvoid}"` for a pointer; the error says
    so ([`[wrap.varargs]`](config.md#[wrap.varargs])).
  - **`[types] templates`** works with `[compile] visibility = "hidden"`:
    the member functions of a listed template were hidden with everything
    else, and none was wrapped. On Imath the wrapped functions go from 189 to 952. An
    instance of a library's own class template that only this list makes
    can be made with `new`, and is held and freed when a function returns it
    by value; its headers are the ones in `[types] template_headers`.
  - **`[types] records`** no longer reports a class as having no definition
    when the entry is an alias, or spells its template arguments differently
    than the compiler does.
  - **`[wrap] exclude_symbols`** takes a pattern for a member function that
    only a header defines. It stopped the wrap as "matched nothing".
  - **An `exclude_symbols` pattern is matched against a C++ function's own
    name, never its return type.** Tools print a function template with its
    return type in front, and patterns were matched against that text. So
    `ns::detail::*` also left out every function that returns a type from
    `ns::detail`, and missed the function templates declared in it, which
    needed a second pattern (`"* ns::detail::*"`). A pattern for a
    namespace now takes what is declared in the namespace, and nothing
    else. A pattern written for the return type in front matches nothing
    now; `wrap` stops and says which pattern and why
    ([Leaving things out](toml.md#Leaving-things-out)).
- **CMake projects** ([CMake projects](graph.md)). Most of this was found
  wrapping CERN ROOT's libraries as one project.
  - **A project that compiles its own code generator.** A source file that
    one of the project's own programs writes during the build (ROOT's
    `rootcling`), or a step that reads one of the project's libraries,
    stopped `build` before anything ran. The project's own build system now
    makes exactly those programs and libraries first, and `build` prints
    which; nothing else of the project is built that way. If one does not
    compile, `build` stops with the project's own compiler output
    ([Files the project generates while it builds](graph.md#Files-the-project-generates-while-it-builds)).
  - **Every C++ library of the project is wrapped as a single C++ library
    is:** constructors and member functions its headers define, calls with
    default arguments left out, objects returned by value that Julia holds
    and frees, `std::string`, `std::string_view`, `std::vector`,
    `std::array` and `std::function`, and thread-local variables
    ([C++ libraries](graph.md#C-libraries)).
  - **A library finds the files beside it.** On Linux each library is loaded
    from `julia/run/`, which is laid out like the project's own build
    folder, so a library that looks for data, plugins or other libraries
    from where it is finds them. `build` lays it out again each time. If a
    library was linked again and `run/` was not, the module stops with an
    error that says to build again ([What you get](graph.md#What-you-get)).
  - **Library file names.** A target with `OUTPUT_NAME`, or with a versioned
    file name, stopped the build. So did a library with no function to
    call: it is now built and loaded for the libraries that link it, and has
    no wrapper of its own.
  - **Types shared between libraries.** A name that two types of one library
    share (ROOT's `TDirectory::TContext` and `TVirtualPad::TContext`) no
    longer stops the wrap of the next library. A struct with a member whose
    class one of the libraries only declares was reported as one type with
    two layouts, and the wrap stopped; it is one type.
  - **A library that exports only constants** stopped the build (Abseil's
    `log_internal_nullguard`). It is built now, and its constants are read
    through the wrapper like any other global.
  - **In a project of several C++ libraries, a class could be missing its
    constructor in Julia, with no message.** The small functions `build`
    compiles for each library were given the same names in different
    libraries, and the later library's were left out. On Abseil one such
    name stood for the constructors of five classes. Each library's are its
    own now. `build` links every C++ library of the project but the first
    again, once.
  - **A library named like one of its classes** (Abseil's `status` library
    and its `Status` class) was refused, or had its class renamed to
    `c_Status`. The library's module now gets an `R` in front (`RStatus`),
    and the class keeps its name ([What you get](graph.md#What-you-get)).
- **Wrapper names, return types and arguments that change.** Each line says
  whether it comes with `wrap` alone or needs a rebuild, where that is
  known, and what became of the old name.
  - **A function returning `std::vector<T>` by value** returns a Julia
    `Vector`, where it returned the C++ object. The object is under the same
    name with `_held`. **One returning `const std::vector<T>&`** returns a
    `Vector`, a copy, where it returned the address. The address is under
    the name with `_ptr`. Rebuild.
  - **A function returning `std::array<T, N>` by value** returns a tuple,
    where it returned the wrapper's struct. The struct is under
    `<name>_struct`. **One returning `const std::array<T, N>&`** returns a
    tuple, a copy, and the address is under `<name>_ptr`. Neither second
    name is written where the library has a function of that name. Rebuild.
  - **A function returning `const std::string&`** returns a `String`, where
    it returned the address. The address is under `<name>_ptr`. `wrap`
    alone.
  - **A `std::string` with its own allocator, returned by value,** is a
    `String`, where it was its bytes. Rebuild.
  - **A `std::string` member** read from an object Julia holds (`o.name`) is
    a `String`, where it was the string's bytes. `wrap` alone.
  - **Where one function reads a `std::vector` and another of the same name
    writes it** (`f(const std::vector<T>&)` beside `f(std::vector<T>&)`),
    the wrapper has the one that writes. Rebuild.
  - **A `const` and non-`const` pair of methods** is one Julia function,
    which now calls the non-`const` one. Where the two return different
    struct types, it returns the non-`const` one's: toml++'s `begin()`
    returned the `const` iterator. The `const` one has no name of its own
    unless `[wrap.rename]` gives it one, keyed by its symbol. `wrap` alone.
  - **Names that differed only in underscores.** The function whose C++ name
    is the shared Julia name keeps it, and every other keeps its own
    underscores: spdlog's `flush_()` is `spdlog_logger_flush_`. The old
    shared name still calls a renamed function wherever nothing else has
    that name with those arguments, so zlib's three-argument `inflateInit`
    works as before. Where two different C++ names still come out as one
    name with the same arguments, the one spelled that way keeps it; where
    neither is, both are left out and `wrap` reports them. `wrap` alone.
  - **Functions that were named by their raw symbol** have their C++ names:
    templates constrained with `enable_if`, such as Imath's
    `Vec3<T>::length` and 51 functions of fmt inside spdlog. Rebuild.
  - **Function templates that return a SIMD vector type** each have their
    own name and class. In Eigen 228 of them shared the name `_vector`,
    which is gone: it was never one function's name. Rebuild.
  - **An enum whose values count up past a gap** (Abseil's `StatusCode`) is
    an enum type, where it was a plain integer type with named constants.
    `wrap` alone.
  - **Types that shared a name** have a name each, with namespace and class
    in front (above). The short name still works and names the type it
    named before, and no enum value an older wrapper had loses its name. A
    struct field of such a type has that type, where it was bytes.
  - **The types a compiler makes for C++20 coroutines** are no longer in the
    wrapper (108 structs in the one for concurrencpp).
  - **A parameter declared `X*&`** is `Ref{Ptr{X}}` and takes a `Ref` of a
    pointer, where it was typed as a reference to the object. `wrap` alone.
  - **A function with a lambda or a local class in its body** has its real
    parameter names and types, where it had `arg1`, `arg2` and `Any`.
    Rebuild.
  - **The short constructor call of a class with a virtual base** names its
    parameters as the header does (POCO's stream constructors). Rebuild.
  - **A shorter method that called a different overload** is gone (Imath's
    `half`, tinygltf's `Value`). Rebuild.
  - **Two overloads Julia cannot tell apart** are one method that raises an
    error naming both, where it called one of them. Give one a name with
    `[wrap.rename]` to call each. `wrap` alone.
  - **A static function's `std::string` parameter** takes no untyped pointer
    (`Ptr{Cvoid}`) where a member function of the same name takes its object
    at that position. `wrap` alone.
  - **Members of different classes given one name with `[wrap.rename]`**
    each take only their own class's objects. `wrap` alone.
  - **New errors where a call used to go wrong:** a Julia string where a
    function keeps it and its class deletes the overload for a temporary
    (pass `M.std_string(text)`; `wrap` alone); an object Julia holds, a
    smart pointer included, where the function takes a pointer to a
    different struct; an address that is not aligned, for a struct the
    library aligns to 16 bytes or more.
  - **In a C wrapper:** an enum that only a header declares has its negative
    values negative, and a bit-flag enum parameter takes any integer that
    fits.
  - **In a recipe:** `"Any"` in `[wrap.varargs]` is an error. Write
    `"Ptr{Cvoid}"`.
- **The first C++ wrapper of a session loads sooner.** It is ready in about
  1 to 2.5 seconds on Julia 1.13, where it took 10, and in under a second on
  Julia 1.14, where it took 3.4. Precompiling RepliBuild after an install or
  an update takes 4 to 7 seconds longer.
- **`clean` keeps what was downloaded.** `clean(toml)` asks before it deletes
  downloaded sources when you run it at the REPL, and keeps them in a script;
  `clean(toml; deps=true)` deletes them. `build(toml; clean=true)` always
  keeps them. Both used to download every dependency again.
- **A build no longer loads your library into the session.** `build` used
  to load the library it had just linked, to check that every symbol
  resolves, and using the wrapper in the same session loaded it again. A
  library whose start-up code refuses to run twice could end the session
  there; llama.cpp is one. The check now runs in a separate process.
- **A new `libJLCS`.** On Linux it is downloaded the first time it is
  needed. A wrapper whose call stubs are compiled ahead of time
  (`aot_thunks = true`, and every Rust crate) must be generated again, and
  says so when it is loaded before that; `use()` does it by itself. A
  `libJLCS` you built yourself must be built again.
- **An installed `JLCS_jll` is used.** When your Julia environment has the
  `JLCS_jll` package in a version this RepliBuild can use, with a library
  for your machine, RepliBuild takes `libJLCS` from it. Otherwise it uses
  its own download, as before. RepliBuild does not depend on `JLCS_jll`.
  `REPLIBUILD_JLCS=jll` asks for that copy, and `check_environment()` says
  which copy is in use ([Set up](install.md)).
- **C++ libraries need LLVM 22 or newer.** RepliBuild asked for LLVM 21 and
  was tested on 22 and 23. With clang 21, a `std::string` parameter took no
  Julia `String`. With an older LLVM, `check_environment()` now says so
  instead of building. C libraries are not affected
  ([What you need](install.md#What-you-need)).
- **`wrap` always says when it could not compile the call stubs ahead of
  time** (`aot_thunks = true`). In one case nothing was printed, and the
  wrapper compiled them at load instead. The failure is reported once, with
  its reason, in `wrap`'s output and at the top of the wrapper file.
- **`long double`** has a section in [Call the wrapper](calling.md#long-double):
  what a call does today, and how to wrap such a function with a small
  converting shim. A C++ function that takes or returns one by value was
  refused with a message about a missing struct layout, and advice that
  could not help. The message now names the type and the parameter, and
  says what you can do.
- **Windows x86-64 and Linux AArch64 are paused, and are not part of this
  release.** RepliBuild still loads on both, with a warning, but nothing is
  tested on either: every change is checked on Linux x86-64 only. On AArch64
  the tests stopped running on 11 December 2026. On Windows every test last
  ran on 30 November 2026, and nothing added after that has run there. Work
  done for Windows before the pause is in the package, and ran there then:
  `libJLCS` compiles again (4.6.0's did not, so C++ wrapping did not work on
  Windows in 4.6.0; `Pkg.build("RepliBuild")` builds it), and a C++ function
  that returns or takes a `std::string` gave and took a Julia `String`, as
  on Linux. Rust crates were never run on Windows
  ([Where it runs](support.md#Where-it-runs)).
- **After updating:**
  - Generate every wrapper again with `wrap(toml)`. Packages loaded through
    `use()` do it by themselves. Rebuild a C++ project as well
    (`clean(toml; deps=false)`, `build`, `wrap`): a rebuild followed by
    `wrap` brings everything in this section.
  - `wrap(toml)` alone is enough for:
    - which of a `const` and non-`const` pair of methods is called, the
      names that differed in underscores, overloads Julia could not tell
      apart, members of different classes under one `[wrap.rename]` name,
      and an enum that counts past a gap;
    - `const std::string&` returns, `std::string` members, the refusal of a
      Julia string where a function keeps it, and `std_string`;
    - a reference to a base class taking a derived object, a `X*&`
      parameter, a function returning a `std::vector` iterator, and a
      struct with a base or member templated on a `const` type;
    - the `long double` message, and the report of call stubs that could
      not be compiled ahead of time.
  - A rebuild is needed for:
    - objects returned by value, the `std::vector<bool>` and
      `std::unique_ptr<T[]>` returns, and thread-local globals; a C project
      with thread-local globals too;
    - `std::function`, `std::string_view`, strings with their own
      allocator, `std::vector` and `std::array`;
    - a smart pointer passing as the object it points at, and
      `RepliBuild.pointee`;
    - virtual methods that take or return a class by value, and the check
      on calls that leave arguments out;
    - the constructors, methods and functions listed under "More of a C++
      library is callable" (of those, only the struct with a base or member
      templated on a `const` type comes with `wrap` alone);
    - `[types] templates` with `visibility = "hidden"`, an instance of a
      listed class template returned by value, and the fixes to
      `[types] records` and to `[types] instantiate` for a `std` function
      and for a function beside a template of its name;
    - the parameters of a function with a lambda or a local class, the C++
      names of functions that were named by their raw symbol, and the names
      of function templates returning a SIMD vector type;
    - `std::string` as text under `-Xclang -fno-use-ctor-homing`.
  - Check your callers for: a `String` passed to a `char *` parameter; a
    struct built with a value for a `_pad_N` field that is gone; a C++
    by-value return used as bytes (`x[]` now); the names moved under "Names
    in a library can no longer break its wrapper"; and every line of
    "Wrapper names, return types and arguments that change".
  - Check your recipes for `"Any"` in `[wrap.varargs]`.
  - Check `[wrap] exclude_symbols` in your C++ recipes. A pattern for a
    namespace, such as `ns::detail::*`, no longer leaves out functions that
    only return one of that namespace's types, so the wrapper can gain
    functions the pattern took by accident. A pattern written for the
    return type in front of a template's name stops `wrap` with an error
    naming it: remove it.
  - Check a C++ recipe that sets `visibility = "hidden"`: look in the wrapper
    for constructors of the library's internal classes. `build` compiles the
    constructors and member functions that a class defines in its header,
    and exports them whatever the visibility, so that Julia can call them
    (since 4.5.1, and more of them in this release). Leave the unwanted ones
    out with a pattern in `[wrap] exclude_symbols`, such as
    `"boost::math::detail::*"`, then build again
    ([Leaving things out](toml.md#Leaving-things-out)).

## v4.6.0 (2026-11-21)

**Julia 1.13 is the oldest release supported; on Julia 1.12, `Pkg.add` keeps
installing the 4.5 releases.** On Linux RepliBuild now brings its own tools
and its own C++ support library, so there is much less to install, and it
wraps Rust crates. After upgrading, every C project links again by itself, C++ projects
should be rebuilt, and every wrapper should be generated again.

- **Rust crates.** `discover`, `build`, `wrap` and `use` work on a Cargo crate
  as it is, with no `extern "C"` and no `#[repr(C)]`: public functions
  (`#[inline]` ones included), structs and enums, `String` and `Vec`, `Box`,
  `Option`, `Result` as a value or a thrown error, a panic as a Julia
  exception, trait objects, callbacks and statics. A generic function is
  wrapped for the types the recipe names. It needs `cargo` and `rustc`, and
  runs on Linux; Windows has not been run ([Rust crates](rust.md)).
- **`libJLCS` is downloaded on Linux.** RepliBuild's C++ support library
  comes ready-made, for x86-64 and AArch64, so a C++ library needs `clang++`
  and LLVM but no MLIR packages and no build step. A library you built
  yourself still wins, and one built before this release must be built again:
  `check_environment()` says so. `REPLIBUILD_JLCS` chooses `local`, `artifact`
  or a path. Windows builds its own, as before.
- **The tools come with RepliBuild on Linux.** `readelf`, `nm`, `objdump`,
  `c++filt`, `git`, `cmake`, `ninja` and the linker for C projects are the
  package's own copies, with the system's used when one cannot start. A C
  library needs only the C library's development files. `REPLIBUILD_TOOLS=system`
  prefers your copies, and `REPLIBUILD_TOOL_<NAME>` names one program. On
  Windows the system's copies stay first ([Set up](install.md)).
- **`llvm-dwarfdump` is no longer required on a machine that only loads a C++
  wrapper**: RepliBuild's own copy is used where the system has none.
- **`check_environment()`** reports where each tool comes from, and has a
  Rust section.
- **The first `discover` of a session takes seconds.** It used to compile
  `build`, `wrap` and `register` before it ran, for a minute and a half.
- **[Support and versions](support.md)** is a new page: which releases get
  fixes, where RepliBuild runs, and what a version number promises.
- **Calls that were wrong, and are now right or refused.** Twenty-two small
  libraries were wrapped and then called from Julia; what that found:
  - Loading a C++ wrapper crashed when any function took, by value, a class
    with a destructor. A move-only class passed by value was copied bytewise.
  - A pointer or reference to an enum was passed as the enum's value.
  - A C++ pointer parameter read whatever it was given as an address: a
    struct value, a Julia function, a `Vector`. It now refuses what C++ would
    not take there, with a `MethodError`.
  - The constructor of a class with a virtual base crashed, and some virtual
    methods were called statically (`Dog_name(puppy)` returned the base
    class's answer).
  - An `extern "C"` function in a C++ library that throws ended the process.
    The exception now arrives in Julia.
  - A signed bitfield read as unsigned; a `char` parameter refused a negative
    value; a `SubString` passed as a C string was read to its parent's end;
    a `signed char*` return came back as a `String`.
  - One `unsigned __int128` in a library refused the whole wrap.
  - A library function named `String`, `Cint`, `eval` or `include`, or a C++
    class named `Bool` or `Integer`, changed Base or broke the module. Such a
    name moves (`String_`, `c_Integer`), and `wrap` prints each move.
- **Found by rebuilding the Hub's packages before this release:**
  - A C++ function written with a `const` number parameter
    (`double scaled(const double x, const int n)`) could return a wrong
    number with no error: `scaled(2.5, 4)` gave `0.0`.
  - A struct whose members are `const`, returned by value, could make every
    call stub of its library fail to load. llama.cpp lost all its C++ calls
    that way.
  - A library with a header meant for one source file only, because it
    defines functions (fmt's `format-inl.h`, clipper2's `clipper.export.h`),
    did not build: the code the build adds for inline constructors and
    methods included that header a second time. The build now leaves such a
    header out, prints its name, and carries on.

  All three are in 4.5.1 as well; 4.5.2 fixes them for Julia 1.12.
- **Wrapper names and calls that change — re-wrap, and update callers:**
  - C++ comparison, shift, arrow and array-`new`/`delete` operators have new
    names (`operatorless`, `operatorlessless`, `operatorminusgreater`, …).
    `operator()`, `operator[]` and `operator,` have their own names
    (`operatorcall`, `operatorindex`, `operatorcomma`) and keep the old
    shared one.
  - Two factory functions that take the same arguments no longer share one
    constructor, where one of them silently won. Each is called by name:
    `Animal(Val(:make_animal), Cint(4))`.
  - A global or a no-argument function named like its struct is `name_()`;
    `name()` stays the zeroed struct.
  - The constructor of an abstract class is refused, as C++ refuses it.
  - A pure virtual method is callable on a pointer the library returns.
  - C++ globals inside a namespace and public static members have accessors,
    named by their scope (`cfg_depth()`).
  - A C enum parameter takes an integer as well as the enum.
  - A `String` that holds a NUL byte is refused, with an `ArgumentError`,
    wherever a C function takes a `const char*`; it used to be cut short at
    the NUL. That includes a function that takes the length as well, such as
    `lua_pushlstring(L, s, n)`, which used to get every byte. Pass
    `codeunits(s)` or a byte vector there.
- **Fixes in what `build` extracts — rebuild, then re-wrap:** an array of
  65536 elements or more had no size; C++ globals outside the global
  namespace; pure virtual methods; and the fact that lets a C++ library's
  `extern "C"` functions be called directly again. Until a C++ package is
  rebuilt, those functions go through call stubs, which is correct and slower.
- **Debug information can be read in-process** on Linux with
  `REPLIBUILD_DWARF=libdw`. It is opt-in and gives the same answer.

## v4.5.2 (2026-11-22)

**For Julia 1.12: three fixes from 4.6.0, and nothing else.** Updating on
Julia 1.12 installs it. Each problem was confirmed on 4.5.1 first.

- **A C++ function written with a `const` number parameter**
  (`double scaled(const double x, const int n)`) could return a wrong number
  with no error. It is called correctly now.
- **A struct whose members are `const`**, passed or returned by value, could
  make every call stub of its library fail to load.
- **A library with a header meant for one source file only**, because it
  defines functions (fmt's `format-inl.h`, clipper2's `clipper.export.h`),
  did not build. The build now leaves such a header out of the code it adds,
  prints its name, and carries on.
- **After updating,** most wrappers need nothing. A wrapper whose call stubs
  are compiled ahead of time (`aot_thunks = true`) should be generated again
  with `wrap(toml)`. A package that failed to build on 4.5.1 with "multiple
  definition of" builds now.

## v4.5.1 (2026-11-17)

**Julia 1.12 stays on the 4.5 releases; update to 4.5.2.** This one carries
the C++ work that followed 4.5.0; everything in it is in 4.6.0 too.

- **A `std::string` parameter takes a Julia string**, `const&` or by value.
- **Inline constructors and member functions are callable.** A constructor
  or method that exists only in a header, which the library itself never
  compiled, is compiled by the build. A constructor or method can also be
  called with its default arguments left out.
- **`[types] records`** names a header-only class nothing in the library
  mentions, so it can be built and passed from Julia
  ([Every key](config.md)).
- **A class that adds only methods to its base** has its layout, so it can be
  passed and returned by value.
- **A class nested in another answers to its full name too**
  (`Outer_Inner` beside `Inner`).
- **A C function's `int` parameter takes an enum value**, as C does.
- **One rename to check for in callers:** a class whose only destructor is
  the deleting one is bound as `<X>_delete_<X>`, no longer `<X>_destroy_<X>`.
- **Calls that crossed wrong:** a `uint8` or other narrow enum passed by
  value to a C++ method read garbage in its upper bytes; a union of a SIMD
  vector and the array of its lanes was refused.
- Builds and wraps of large C++ packages are faster, with identical output.
- **Rebuild, then re-wrap,** for the string parameters, the inline
  constructors, methods and default arguments, `[types] records` and the
  layouts; a re-wrap is enough for the rest.
- **Known problems in 4.5.1, fixed in 4.5.2 and 4.6.0:**
  - A C++ function written with a `const` number parameter
    (`double scaled(const double x, const int n)`) can return a wrong number
    with no error.
  - A struct whose members are `const`, returned by value, can make every
    call stub of its library fail to load.
  - A library with a header that defines functions for one source file only
    (fmt's `format-inl.h`, clipper2's `clipper.export.h`) does not build.

## v4.5.0 (2026-11-14)

**Every C++ wrapper must be generated again, and the project is rebuilt for
the new decoders.** The Tier 2 thunk for a function returning a record C++
passes by reference (`std::string`, `std::map`, any class with a non-trivial
destructor) changed its convention and its name: a wrapper written by 4.4.0 or
earlier fails to load with a message saying to re-wrap, instead of calling the
old thunk. Linux AArch64 is supported, a `std::string` returned by value is a
Julia `String`, and overloads that were one method are separate methods. Julia
1.12 is the oldest release supported (`Project.toml` admitted 1.10 and 1.11,
which nothing tested).

- **Linux AArch64.** The AAPCS64 struct rules (a homogeneous floating
  aggregate in floating registers, 16 bytes or less in general registers,
  larger by reference) on both tiers, and the JIT fixes the first arm64 run
  needed. CI runs devtests on an arm64 runner. macOS is still refused, and
  Windows on ARM is not built.
- **`std::string` returned by value is a `String`.** The wrapper reads the
  characters where C++ built the object and ends it there; libstdc++'s and
  libc++'s layouts, `char` strings only. A string the wrapper cannot decode
  keeps its bytes, with the reason in a comment beside the call. Needs a
  rebuild: the layout is recorded at build time. A `std::string` parameter
  still takes the byte stand-in (on the Not Yet Built list).
- **`std::tuple`, `std::optional` and `std::complex` by value are callable**,
  laid out from their bases; `std::complex<long double>` on both conventions.
- **Pass-by-reference returns were built in a dead frame.** Every Tier 2
  function returning such a record moved the object's bytes out of the thunk's
  own stack; it held while the bytes meant the same at any address, and
  libstdc++'s short string does not. The object is now built in the caller's
  buffer. This is the thunk convention change above.
- **C++ overloads dispatch on a pointer's target and on an enum.**
  `GetID(const char*)` and `GetID(const void*)`, or `f(Kind)` and `f(int)`,
  were one Julia signature, and the one kept was whichever came last. The
  positions an overload set disagrees on now take a `Union` of what callers
  pass (`String`, `Ptr`, `Ref`, a `Managed` object, an `AbstractVector`), or
  the enum itself; every other pointer position stays `::Any`. An argument
  outside that `Union` is a `MethodError` where it used to pick an overload.
  An rvalue overload beside its `const&` twin is not emitted (a move where the
  caller meant a copy).
- **`[wrap.rename]`.** A table of `key = "julia_name"`, keyed by the mangled
  symbol or the derived Julia name (anchored globs), applied inside the one
  name derivation so every emitter binds the chosen name. For Boost.Math's
  600-character template names ([TOML reference](config.md)).
- **Wrapper names and types that change — re-wrap, and update callers:**
  - C enums are open types (`primitive type E <: RepliBuild.OpenEnums.OpenEnum`)
    instead of `@enum`: any value of the underlying type is a value
    (`VTERM_KEY_FUNCTION(n)`), declared values print by name, undeclared ones
    as `E(v)`. Integer conversion and `ccall` passing are unchanged.
  - A pointer or reference return is `Ptr{T}` when the wrapper emits `T`
    (opaque handles included); `void*`, function pointers and mutable records
    stay `Ptr{Cvoid}`. Typing is not ownership: no finalizer is attached.
  - `[types] templates` entries written through a typedef
    (`std::vector<Point64>`) yield the container's table and a factory named
    as written; an entry that yields nothing is a warning, not an empty table.
- **Graph mode** (a CMake project as one package): one Julia type per C++
  type across the graph's libraries, and an imported enum brings its values
  (`World.Happy === Hello.Happy`); the project can be a pinned
  `[dependencies]` checkout (`[graph] dependency`); object-library sources,
  versioned sonames and file-local types (libwebp builds).
- **Calls that crossed wrong:**
  - A C record whose eightbyte holds a float beside integers or bytes (a union
    of `int` and `double`, a float next to a bitfield) was an ABI trap; it
    crosses as C does. The last 31 Hub C stubs are calls.
  - A C++ record over-aligned only through a member's `alignas` was read from
    the wrong stack slot by `ccall`; it goes to Tier 2.
  - A derived class whose trivial destructor aliases its base's (tinyxml2's
    `~XMLComment`) carried the base's destructor symbol, so its finalizer ran
    the base destructor.
  - A method proxy's owner could be collected during a Tier 2 call; it is kept
    alive across the call.
  - A thunk's callee in the C++ runtime library (a `basic_string` member the
    library calls but does not instantiate) binds through the library's own
    handle; one the handle cannot resolve is dropped with a warning instead of
    blocking the JIT.
- **Builds and tooling:**
  - A git dependency prints its clone and fetch progress at a terminal.
  - The Tier 1 slice cache is per libLLVM major, so two Julia releases on one
    checkout no longer re-slice each other on every wrap.
  - `test/suites.jl` is the one list of test files; `test/devtests.jl
    --changed` runs what a diff touches. `test/tools/cpp_thunk_coverage.jl`
    measures C++ coverage on the Hub as `c_ccall_coverage.jl` does for C.
- **Fixes in what `build` extracts — rebuild, then re-wrap:** the string
  layout; toolchain records laid out from bases; destructor attribution for
  aliased destructors.

## v4.4.0 (2026-11-08)

**A function that returns or takes `std::pair`, `std::array` or
`std::string_view` by value is callable, and a dependency can be a tarball.**
Generated wrappers change some names and parameter types (below), so this is a
minor release.

- **Standard-library records by value.** A record the library passes, returns
  or holds by value keeps its layout when it is declared in a toolchain header,
  and the wrapper emits it as a struct (`pair_double_double`, with `first` and
  `second`). This covers `std::pair` in every shape, `std::array`,
  `std::string_view`, and a library struct with one of them as a member. Only
  what an exported function crosses by value is kept; the standard library's
  own internals are not. `std::tuple`, `std::optional` and `std::complex` are
  still ABI traps. A struct that derives from an empty base (`std::pair` does,
  and so does a library `struct P : Tag { … }`) crosses by value; it was an ABI
  trap.
- **Archive dependencies.** `[dependencies.<n>] type = "archive"` with `url` and
  a required `sha256` fetches a tarball (any format Pkg reads), checks the hash
  before unpacking, and walks it like a git checkout, from `subdir` or the
  archive's single top directory. A changed pin fetches again
  ([TOML reference](config.md)). A local dependency's `exclude` is now applied,
  and its headers count as the project's own for the shim-header check.
- **Wrapper names and types that change — re-wrap, and update callers:**
  - An enumerator whose name is also a struct, function, global, constant or
    another enum's member is bound as `<enum>_<name>` (Boost.JSON's
    `kind::object` is `kind_object`, because `object` is a struct). Before, the
    later definition silently replaced it. An enumerator that collides with
    nothing keeps its name, and a wrapper that would bind any name twice is
    refused when it is written.
  - A parameter that is a reference to a type Julia cannot hold (`long
    double&`, `__int128&`) is `Ptr{Cvoid}`, the address of a buffer you own,
    instead of `Ref{Any}`.
  - C++ overloads that differ only in an integer parameter's width are separate
    methods: those positions keep their C type (`value::Cint`,
    `value::Clonglong`), and the rest stay `::Integer`.
- **Calls that crossed wrong:**
  - A Tier 2 integer argument narrower than its C parameter (`Int8` for an
    `int`) was read past its storage and gave a different value on every call.
  - A function returning a pointer or reference to a standard container
    (`path::native()`) was declared as returning the container itself, and
    the caller got an address on the thunk's stack.
  - A record with a `*` or `&` inside its template arguments
    (`pair<T*, bool>`, `result<T&, E>`) was treated as a pointer; on Windows
    that was an access violation.
  - SIMD vectors (`__m128`, `vector_size`) passed by value, bare or inside a
    record, crossed lane by lane on both tiers; they now classify by their size
    or are refused, on Linux and Windows.
  - A C++ name containing `\x` (a `char` template argument) failed the whole
    library's Tier 2 module, and so did two records whose names differ only in
    punctuation.
  - A record outside namespace `std` named like a standard one
    (`boost::core::string_view`) was skipped as standard-library internal.
- **Builds:**
  - A failed build no longer leaves the previous build's project hash, so the
    next build cannot report "project unchanged" over a broken library. A
    compiler that never started counts as a failure.
  - Fedora's binutils are recognised as GNU binutils.
- **Fixes in what `build` extracts — rebuild, then re-wrap:** the toolchain
  records and empty bases above; the scope recorded on each struct (the `std`
  check); SIMD vector facts, including a 3-lane vector's size; `nounwind` for a
  C++ library linked from several IR modules.

## v4.3.1 (2026-10-31)

**Multi-library projects build and wrap from CMake's own build graph.**

- **Graph mode.** A `[graph]` section ([TOML reference](config.md)) builds a
  CMake project of several libraries. RepliBuild runs only CMake's configure
  step and reads its File API: every target, its sources, flags, defines and
  include path, including what it inherits from the libraries it links. It runs
  the build steps that write generated sources, compiles and links each library
  itself (C libraries with Julia's clang, C++ with the system clang), and
  extracts each one's metadata. `wrap` writes one wrapper per library and a
  graph module that includes them in load order, so `G.Shapes.f(…)` calls a
  function of the `shapes` library. A library named like a Julia binding gets
  an `R` (`Core` → `RCore`). `register` and `use` handle the graph as one unit.
  Types are still per library: a struct two libraries share is a different
  Julia type in each wrapper.
- **Git submodules.** `[dependencies.<n>] submodules = ["libs/math"]` fetches
  exactly those submodules of a git dependency, at the commits its pinned
  `commit` records, so a library inside a superproject such as `boostorg/boost`
  no longer needs a dependency of its own.
- **`[wrap] shim_defines`** builds a single-header library's implementation
  (`STB_IMAGE_IMPLEMENTATION`) from the TOML, in the shim file only.
- **C++ finalizers free what they own.** A `Managed<X>` or factory struct calls
  the library's deleter function for the class, else its deleting destructor;
  a class with neither gets no owning type. Re-wrap to pick it up.
- **A Tier 2 record holding a template member** (`std::array`, `std::pair`, a
  project template) keeps its size when it crosses by value.
- **`clean(toml; deps=false)`** keeps the vendored git clones, so a rebuild from
  cold checks their pins instead of fetching them again.
- **`ingest` registers the way `discover` does:** only with `build=true,
  wrap=true`, after wrapping. A bare call writes the TOML and nothing else.
- **`Pkg.build` builds the JLCS dialect on Windows**, and rebuilds it after an
  LLVM minor upgrade.
- **Fixes in what `build` extracts — rebuild, then re-wrap:**
  - Tier 2 on Linux classifies a record passed or returned by value from its
    DWARF facts, not from the body it crosses as. Records with padding, nested
    records, unions, bitfields, `long double` or `__int128` crossed wrong.
  - Tier 3 on Linux places a by-value record C aligns to 16 in the stack slot C
    reads, or refuses the call.
  - Template parameters are read on Linux, and `const void *` is recorded as
    itself instead of an unknown type.
  - On Linux every library binds its own exported functions to itself
    (`-Bsymbolic`), and Tier 1 slices name them by alias: a library that Julia
    also loads (zlib) no longer calls Julia's copy.
- **`surface_types_only`** keeps the records a signature spells with template
  arguments.
- **Header enums** come only from the project's own headers, and
  **`scaffold_package`** includes the wrapper file `wrap` writes.
- Parallel builds no longer clear the caller's `LD_LIBRARY_PATH` and `CPATH`.

## v4.3.0 (2026-10-23)

**The registry builds a project where it lives; AOT thunks come from `wrap`.**
`register` and `use` change what they do (below), so this is a minor release.
v4.2.1 was never registered: its changes reach users with this release.

- **ABI fixes from the differential fuzzer**, which generates C records and
  functions and checks both tiers against the compiler.
  - Tier 3 (C): whether a record comes back in registers or through a hidden
    buffer is decided per target, from real alignment; that buffer has the
    record's alignment; one `long double` parameter refuses that function, not
    the whole wrapper; records and enums named after Julia keywords are spelled
    as declared; a module name never starts with a digit.
  - Tier 2 (C++): unions and bitfield records pass and return by value as their
    bytes; `#pragma pack` bodies stay packed; bitfields wider than 32 bits get
    working accessors.
- **Switching Julia or the C++ toolchain** rebuilds what the switch affects.
- **Rebuild, then re-wrap.** Member sizes, record alignment, names that
  several types share, and function-pointer parameters are now recorded in the
  metadata. The first build also compiles every file once more, because IR file
  names changed.
- **The registry builds a project where it lives.**
  - `register` builds and wraps the project in place, vendors the build to
    `~/.replibuild/builds/<hash>/`, and adds a Julia package around it to your
    Julia environment (`env`, default the `@v#.#` one). `using MyProject` loads
    it from there, and `use("myproject")` loads it too.
  - `use` follows edits by rebuilding the project in place, and loads the last
    vendored build if the project has moved.
  - A bare `discover` no longer registers anything; `discover(...; build=true,
    wrap=true)` ends by registering.
  - The registry no longer copies a project's sources into itself, so two
    projects with the same relative paths can no longer overwrite each other.
  - A project registered by an earlier RepliBuild keeps building the copy that
    version made. Register it again, from the project.
- **AOT thunks in one pass.** With `[compile] aot_thunks = true`, `wrap`
  compiles the thunks library as its last step, for exactly the thunks the
  wrapper binds; `build` no longer compiles thunks. A new package used to need
  `build` and `wrap` twice.
- **The same source wraps the same** on Julia 1.12 and 1.13 and after an
  upstream edit. A regenerated wrapper changes once: lambda closure types are no
  longer emitted, and where several types share a name, the definition kept is
  chosen by content.
- **A call that passes by value a type whose name several types share** is an
  ABI-trap stub that says why, instead of using whichever layout was kept.
- **Function-pointer types carry their parameter lists**, and a callback's
  `@cfunction` example comes from its own typedef or DWARF signature, never
  from a name match.
- **Windows links are reproducible**: the same IR gives the same DLL, so
  `LIBRARY_SHA` changes only when the library does. A link longer than one
  Windows command line goes through a response file.
- **`scaffold_package`** writes a RepliBuild compat entry that admits the
  RepliBuild that generated the package. It wrote `RepliBuild = "2"`, which
  resolved RepliBuild 2.x.

## v4.2.1 (2026-10-17, released in v4.3.0)

**LLVM.jl 10.** LLVM.jl compat widens to `9, 10`. Tier 1 (experimental, off by
default) reads the names LLVM.jl 10 changed the meaning of, so it behaves the same
on both, and a Slicer exception demotes that one function instead of failing the
wrap. On Windows, `[wrap.tier1] allow_setjmp` is ignored with a warning. No API
change; a 4.2.0 wrapper keeps working.

## v4.2.0 (2026-10-16)

**LLVM 23 and Windows, end to end.** New: `[platform.<host>]` tables in
`replibuild.toml`, JSON 1.x, the JLCS dialect on LLVM/MLIR 23, and end-to-end
coverage of AOT thunks. Behaviour changes: relative `[compile]` paths resolve
against the project root, codegen runs at `[link] optimization_level`, and a C++
package compiles its `.c` files with the system clang. A 4.1.1 wrapper keeps
working. Build-time fixes, the libc++ exports among them, need a rebuild;
generator fixes need a re-wrap.

## v4.1.0 and v4.1.1 (2026-09-24, 2026-09-27)

**Bounding the wrap surface.** `RepliBuild.DAGDiff` is removed (it was
exported), and `[wrap] dag` is ignored with a warning. New keys, all opt-in:
`[compile] visibility`, `[wrap] exclude_symbols`, `[wrap] surface_types_only`
and `surface_types_extra`. `[link] link_dirs` now emits an rpath as well as
`-L`. 4.1.1 is a patch of generator and DWARF-reader fixes: no new keys, nothing
removed, and a 4.1.0 wrapper is unchanged until it is regenerated.

## v4.0.0 and v4.0.1 (2026-09-05, 2026-09-13)

- **Windows is supported.** `x86_64-w64-windows-gnu` (mingw, MSYS2 CLANG64) —
  not MSVC. See [Install](install.md). macOS is still refused at load, because
  the AAPCS64 ABI classifier is not built.
- **C bitflag enums are integer aliases, not `@enum`s.** This appears when you
  **regenerate** a wrapper; existing ones are unchanged until then. An enum whose
  members are a mask now emits `const Flags = Cuint` plus named constants, so
  `A | B` works and can be passed. Detection is conservative — 59 of 544 enums
  across the shipped Hub wrappers reclassify — but if you had been matching on an
  enum instance, or printing one and expecting its name, that is what changed.
  `Ptr{Flags}`, `ccall` arguments typed `Flags`, and `export` all behave as
  before.
- **4.0.1** made Julia 1.13 (libLLVM 20) work. No API changes.

## What still matters from the 3.x line

Calling code written against older generated APIs may need these updates:

- **A pointer parameter takes a pointer or a `Ref`.** Overloads that accepted a
  struct value for an `S*` parameter were removed: the callee got a pointer to
  a temporary copy. A by-value struct parameter still takes the value.
- **`char*` returns are `Union{String,Nothing}`.** NULL is `nothing`, not an
  exception. Declare malloc'd returns in `[wrap.cstring_owned]`. Every such
  function has a raw `<name>_ptr` sibling.
- **`[wrap.varargs]` lists Julia types, variadic arguments only**, as a list of
  lists: `f = [["Cint"]]`. C types belong in `[wrap.macros]`, not here.
- **`discover(force=true)` preserves hand-edited keys** (templates, macros,
  varargs, shim headers, cstring ownership). Keep the rest of a hand-written
  config in version control anyway.
- **Vendored wrappers resolve their `.so` sibling-first**, so a copy in `lib/`
  stays bound to the `.so` next to it.

## Where to read more

- [CHANGELOG.md](https://github.com/obsidianjulua/RepliBuild.jl/blob/main/CHANGELOG.md)
  — every release, including the v3.0 generated-API break and the inheritance
  work in v3.0.1.
- Dated engineering notes (contributors): [`docs/updates/`](https://github.com/obsidianjulua/RepliBuild.jl/tree/main/docs/updates)
  in the repo.
