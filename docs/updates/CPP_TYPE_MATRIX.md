# C++ standard-library types: where a wrapper stands

A measurement, not a design. One small library per type family is built,
wrapped, and called from Julia the way a wrapper's user would call it. For each
type: can Julia make one, pass one, read one back.

To measure again (about ten minutes, no Hub, no network):

```bash
julia --project=. test/tools/cpp_type_matrix.jl
```

The libraries and probes are `test/tools/cpp_type_matrix/<family>/`. A probe
uses what the manual gives a user (`docs/src/calling.md`) and nothing else.
Everything from "The measurement" on is the tool's output, unedited.

## What it shows

Measured 2026-12-25 with RepliBuild 5.0.0 plus unreleased changes on `main`,
Julia 1.13, Linux x86-64, clang 23 with libstdc++ 16, thunks compiled at load.
Not measured: thunks compiled ahead of time, libc++, AArch64, Windows. First
measured 2026-11-23; what each measurement found and has since been fixed is at
the end of this section.

**No case is wrong and none kills the process.** 393 cases: 360 work, 11 are
handles, 3 take no plain Julia value, 4 are refused, 12 have nothing to pass
or cannot be used, 3 are errors (explained below). This is the third
measurement of the day. The first two had 392 cases: 323 worked in the morning,
and 334 after the six gaps it found were closed. The 25 cases that moved since
are the positions that took no Julia value, and what those types gave back; one
case was added (a wide string member, written) and one renamed (making a
`std::variant<int, double>` is now making one that lasts, as for the other
variant). None stopped working. The record before that day had 223 cases, 157 of
them working (2026-12-07, with the `array` family measured again on 2026-12-09);
registered 5.0.0 with its own probes gives the same counts. Against that record,
the morning's measurement had 23 cases working that did not before, and 169 new
ones for what was not there to try, 59 of them in a new family, `members`. What
moved, by family:

- **`map`**: a returned map is a `Dict` and a returned set a `Set` (they were
  handles); a `Dict` goes in (it was not taken); a set is made from Julia (there
  was no way).
- **`sequence`**: a returned `std::deque` or `std::list` is a `Vector` (a
  handle), and both are made from Julia (no way).
- **`optional`**: a returned one is its value or `nothing` (a handle), and a
  value goes in (no way).
- **`variant`**: `std::variant<int, std::string>` is the value it holds, both
  ways (refused, and no way); `std::variant<int, double>` by reference takes a
  number (no way).
- **`initializer_list`** and **`span`**: a Julia `Vector` goes in (not taken).
- **`stream`**: a `std::istream&` takes an `IO`, a string or bytes, and an
  output stream is made from Julia (no way for either).
- **`shared_ptr`** and **`unique_ptr`**: the object one owns is read through
  `RepliBuild.pointee` (its bytes had to be taken apart by hand).

- **`unique_ptr`** and **`members`**, second measurement: a returned
  `std::vector<std::unique_ptr<T>>` is held and ended once and read in place
  with `RepliBuild.elements`, as a member too (it leaked, and was refused).
- **`shared_ptr`**, second measurement: a smart pointer goes where its object is
  taken by `const&` (an error).
- **`stream`**, second measurement: `M.std_ostringstream()` and
  `M.std_istringstream(x)` go where their own class is taken by reference, and
  an `IO` goes there too (not taken).
- **`complex`** and **`members`**, second measurement: a Julia complex number
  goes where C++ takes a `std::complex` by value or by reference, and a
  `Vector{ComplexF64}` where it takes a vector of them (not taken); a
  `std::array` member converts to its tuple and takes one, and a `std::complex`
  member takes a Julia complex number (an error, and not taken).

- **`complex`**, third measurement: a `double` parameter takes an integer, as in
  `cx_make(3, 4)`, or any other real number (not taken).
- **`pair_tuple`** and **`members`**, third measurement: a `Pair` or a tuple of two
  goes where C++ takes a `std::pair` of plain data, a tuple where it takes a
  `std::tuple` of plain data, and a `Pair` at a `std::pair` member (not taken: the
  struct had to be built).
- **`string`**, third measurement: a `std::string&` the function writes takes a
  `Ref` of a Julia string, `r = Ref("abc")`, and `r[]` is the result (not taken).
- **`string_view`**, third measurement: a `Vector{String}` goes where C++ takes a
  `std::vector<std::string_view>` (not taken), and one returned is a
  `Vector{String}` (each element was a pointer and a length).
- **`path`**, third measurement: a `String` goes where C++ takes a
  `std::filesystem::path` (not taken), one returned is a `String` (a handle), and
  `M.std_filesystem_path("a/b")` makes one that lasts (no way).
- **`wide_string`** and **`members`**, third measurement: a `String` goes where C++
  takes a `std::wstring` (not taken), a returned `std::wstring` or `std::u16string`
  is a `String` (a handle), and so is a `std::u8string` (no way);
  `M.std_wstring("text")` makes one that lasts (no way). A `std::wstring` member
  reads as a `String` (no way) and takes one (the new case).
- **`vector`** and **`members`**, third measurement: a `Vector{Bool}` goes where C++
  takes a `std::vector<bool>` (not taken; nothing made one), one returned is a
  `Vector{Bool}` (a handle), and a member reads as one (no way).
- **`variant`**, third measurement: `std::variant<int, double>` by value takes a
  number, and one returned is the number it holds (both refused).
- **`span`**, third measurement: a `std::span<const int, 3>` by value takes a vector
  of exactly 3 (refused).

Old cases were changed to say this, in the first and the third measurement: they
read a type as the handle or the struct it used to be, or said that nothing makes
one.

### Earlier measurements

Measured 2026-12-07 with a Julia vector taken, written and returned where
C++ has a `std::vector` of plain data (RepliBuild 4.6.1 plus unreleased
changes).

No case was wrong and none killed the process. 218 cases: 151 work, 26 are
handles, 15 take no plain Julia value, 4 are refused, 19 have nothing to
pass, 3 are errors. The measurement of 2026-12-05 had 205
cases: 132, 30, 15, 4, 21 and 3. The six `std::vector` rows moved and nothing
else, in two measurements on 2026-12-07 (the whole matrix was run for each).
The first: a Julia `Vector` goes in by value, by `const&` and by `&&` (it was
not taken); a vector returned by value is a Julia `Vector` (it was a handle),
of numbers, of a library struct, of strings and of vectors; a
`Vector{String}` and a `Vector{Vector{Int}}` are values Julia makes (there
was no way); and a `const std::vector<int>&` return is a `Vector`. Eleven
cases were added with it, all in the `vector` family: they try what was not
there to try. The second: a `std::vector<int>&` the library writes (an
out-parameter) takes a Julia `Vector` and writes the result back into it (it
was the one case not taken in the first, 216 cases with 148 working), and two
cases were added that have the library fill a `Vector{String}` and a
`Vector{Vector{Cint}}`. `std::vector<bool>` did not move, by the build's
compiler's answer, and one case says so (a `Vector{Bool}` is not
taken). The measurement of 2026-12-04 had 203
cases and 128 working. Two rows moved then and nothing else: a `String` at a
`std::string_view` parameter went from not taken to working (one more case
tries it by reference, with a NUL inside and as a `SubString`), and a
`const std::string&` return went from a handle to a `String` (one more
case reads the address under `<name>_ptr`). Before that, on 2026-12-04, a
record with a `std::string` member was added
(read through a pointer: works; returned by value from a library whose
record is defined in a source file: its bytes), and the `first` of a
`std::pair<std::string, int>` went from a handle to a `String`. The
measurement of 2026-12-02 had 198 cases; the three added after it are text
in a `std::function`'s call. The measurement of 2026-11-27 had 193 cases: 111, 32, 20, 5, 22
and 3; every case that moved then is in the `function` family, which also
gained five. The measurement of 2026-11-24 had 10 wrong.

### What the coverage tool says

The coverage tool reads these wrappers as 100% bound: 310 of 310 functions, none
refused. That counts a function whose thunk the wrapper invokes. The matrix
asks what a user can do with it.

### Works with a Julia value

Arrays, since 2026-12-07. A Julia vector goes in where C++ takes a
`std::vector` of plain data by value, by `const&` or by `&&`; a Julia `Vector`
goes in where the library writes one (a `std::vector<T>&`) and holds the
result afterwards; and one returned by value or by `const&` is a Julia
`Vector`: of numbers, of a library struct, of other vectors, of strings.

- **The elements are copied each way**, by two functions the build compiles
  for the type. A vector of another element type is converted first (a
  `Vector{Int}` or a range for `std::vector<int>`), and an element that does
  not fit is an error before C++ runs.
- **The C++ object is still there** under the name with `_held` (what the
  function returned before), and the address of a vector the library keeps
  under the name with `_ptr`.
- **An out-parameter is copied in and copied back**: a `std::vector<int>&`
  the library writes takes a Julia `Vector`, which is resized and overwritten
  with what the library left when the call returns. A `CppVector` or a held
  object passes there too, and is written where it is.
- **`std::vector<bool>` is a Julia vector too**, though C++ packs it into bits: a
  `Vector{Bool}` or a `BitVector` goes in, and a `Vector{Bool}` comes back.

Numbers. A `double` or a `float` parameter takes any Julia real number, as an
integer parameter takes any `Integer`. Overloads that differ in the number type
are told apart by it (the manual has the rules).

Every other container, measured 2026-12-25. A `std::map` or
`std::unordered_map` is a `Dict`, a `std::set` or `std::unordered_set` a `Set`,
a `std::deque`, `std::list` or `std::forward_list` a `Vector`, a `std::multimap` a
`Vector` of `Pair`s, an optional its value or `nothing`, a variant the value it
holds, and a sequence class of the library's own a `Vector`: taken and returned.
One the library writes changes the caller's own `Dict`, `Set` or `Vector`, or a
`Ref` for an optional and a variant. They nest: a map of vectors, a vector of
pairs, of tuples, of `shared_ptr`s and of objects with a destructor were tried.

- **A `std::initializer_list` takes a vector or a tuple**: of numbers, strings,
  pairs, complex numbers, lists, and objects the library returned.
- **A `std::span` takes a vector**, and the library writes into it where the
  elements are not `const`. A returned span is a `Vector`. A
  `std::span<const int, 3>` takes a vector of exactly 3; any other length is an
  `ArgumentError`.
- **A `std::ostream&` takes any `IO`; a `std::istream&` takes an `IO`, a string or
  bytes.** So do `std::ostringstream&` and `std::istringstream&`. A constructor
  that keeps the stream takes `M.std_ostringstream()`, which also goes where its
  own class is taken by reference.
- **One that lasts** is made with `M.std_vector_int([1, 2, 3])`,
  `M.std_map_std_string_int(Dict(…))`, `M.make_Ring(1:3)` or `M.std_string("…")`,
  for a function that keeps the address. An optional and a variant have no such
  maker.
- **`RepliBuild.elements` reads a held one in place**, with no copy.
- **A Julia complex number goes where C++ takes a `std::complex`**: by value, by
  `const&`, through a `Ref` where the function writes it, and as the element of
  a vector, a list or a span (`Vector{ComplexF64}`). What a function returns is
  still the wrapper's struct, which `convert(ComplexF64, x)` reads.
- **A `std::pair` or a `std::tuple` of plain data takes a `Pair` or a tuple**: by
  value and by reference, and through a `Ref` where the function writes it. What a
  function returns is still the wrapper's struct, which `convert(Pair, x)` and
  `convert(Tuple, x)` read.
- **A `std::vector<std::string_view>` takes a vector of strings**, and one returned
  is a `Vector{String}`. The views are over the Julia strings for the length of the
  call.

Text. A `String` goes in where C++ takes `std::string_view`, by value or
by `const&` (since 2026-12-05: a view over the Julia string's own bytes for
the call, so a NUL inside is a character and a `SubString` needs no copy),
and a `const std::string&` return is a `String`, with the address under
`<name>_ptr`. And `std::string` as before: a `String` goes in where C++ takes `std::string` or
`const std::string&`, and a returned `std::string` is a `String`. Since the third
measurement of 2026-12-25:

- **A `std::string&` the function writes takes a `Ref` of a string**, which holds
  the result after the call. A bare `String` there is an `ArgumentError`, since what
  the function wrote would be lost.
- **`std::filesystem::path`, `std::wstring`, `std::u16string` and `std::u8string` are
  a `String`**, taken and returned. The C++ object is under the name with `_held`,
  and `M.std_wstring("text")` and `M.std_filesystem_path("a/b")` make one that lasts.

### Works with a Julia function

`std::function`, since 2026-12-02. A Julia function, a closure or any
callable goes in where C++ takes one by value, by `const&` or by `&&`, and
the library may keep it and call it later. One the library returns by value
is held where C++ built it; that one, and one the library owns behind a
pointer, are called from Julia. `M.function_int_int(f)` makes one to keep.

- **A Julia error in it comes back from the call** as the error it was, and
  an empty one called from Julia is an exception.
- **A `@cfunction` pointer and an untyped pointer are not taken, on purpose**: an
  untyped pointer says nothing of what it points at, and a `@cfunction` pointer is
  one. Read as a `std::function`, it would end the process. Pass the Julia function
  itself; a typed pointer the library returned passes.
- **A plain C function pointer (`int (*)(int)`) does not take a Julia function, on
  purpose**: it is one address, with no place for what a closure holds. It takes a
  `@cfunction` pointer to a named function.
- **A `std::string` in the function's own call is a Julia `String`**, since
  2026-12-04: by value, `const&` or `&&`, and one it returns. A string the
  function is to write (`std::string&`) is its address, which a function of
  the library writes through.
- What a signature may take is in the manual (`docs/src/calling.md`,
  "std::function"); any other class by value and `long double` are not
  carried.

The three refused on purpose are the only cases left that say NOT TAKEN.

### Members of a live object

New on 2026-12-25. `RepliBuild.member(x, :name)` reads a member of an object
Julia holds or the library points to, `RepliBuild.setmember!` writes it,
`RepliBuild.elements(x, :name)` reads a container in place, and
`RepliBuild.memberptr(x, :name)` is its address. Every write was checked by the
library, not by reading it back.

- **Read and written**: numbers, an enum, an array, a `std::string`, a
  `std::wstring`, a vector of numbers, of strings and of structs, a map, a set, a
  deque, an optional, a variant, a `std::atomic<int>`, a `std::complex` (as the
  wrapper's struct), and a member of a struct held inside.
- **Read, and refused when written**, with the reason: a `std::string_view`, a
  smart pointer, a `const` member.
- **A `std::pair`, a `std::tuple`, a `std::complex` and a `std::array` are the
  wrapper's struct here.** The array's struct converts to its tuple, and
  `setmember!` takes a tuple for an array, a Julia complex number for a
  `std::complex`, and a `Pair` for a pair of plain data. The halves of any pair are
  read and written by name (`member(r, :pr, :first)`). The elements of a tuple that
  holds a string read one at a time, by the C++ library's internal field names.
- **Read**: a `std::vector<bool>`, as a `Vector{Bool}`. The manual says how to write
  one; no case tries it.
- **Bytes**: a `std::function`.
- **A `std::vector<std::unique_ptr<T>>` member is read in place** with
  `RepliBuild.elements(x, :name)`: each object's address. It is not copied out
  and not written, since C++ cannot copy it.

### Works as a struct with fields

`std::pair`, `std::tuple`, `std::complex`, `std::chrono` durations and time
points, `std::bitset`, `std::error_code`. Passed and read back; all can be
made from Julia but the last. A pair, a tuple and a complex number also go in as
the Julia value (above); the struct is what comes back, and is still taken.
(`std::string_view`, `std::span` and `std::initializer_list` take and give Julia
values now, above; the struct, built by hand from a pointer and a length, is still
taken.) (`std::array` is a Julia tuple since 2026-12-09:
taken, returned, and written through a `Ref` of one; its struct is still
taken and is returned under `<name>_struct`.)

- **Inside a container** a `std::pair` is a `Pair` and a `std::tuple` a tuple, with
  no struct.
- **A tuple's fields have the C++ library's names**, last element first:
  `_M_head_impl`, `_M_head_impl_1`, `_M_head_impl_2`. `convert(Tuple, x)` gives the
  elements in C++'s order.

### Works through a container object

`std::vector<int>`, `<double>` and of a library struct, `std::map<int, int>`
and `std::unordered_map<int, int>`: `create_std_…()` gives an object that
behaves like a Julia collection, and the library takes it by value or by
reference. For a vector a Julia vector does the same everywhere (above); the
object is for a vector the library should keep, or one too large to copy on
every call.

- `std::vector<std::string>`, `std::vector<std::vector<int>>`, `std::set`,
  `std::deque`, `std::list` get no `create_std_…()`. They need none: a Julia
  value goes in, and `M.std_set_int(…)` and the like make one that lasts.
- `std::map<std::string, int>` gets one whose keys are `Ptr{Cvoid}`: a `String`
  key is a `MethodError`. `M.std_map_std_string_int(Dict("one" => 1))` works.
- An empty `create_std_basic_string_char()` is zeroed memory, not a
  constructed string: `String(s)` on it is an error until the library has
  written into it. `M.std_string("")` is a constructed one.

### Held where C++ built it: a handle that is ended

The smart pointers, `std::stack`, `std::any`, a `std::pair` holding a string; and
any container, path or wide string, under the function's name with `_held`. Since
2026-11-27 each is the C++ object itself, kept in the storage the call built
it in, and Julia runs its destructor when it collects the object or at
`RepliBuild.release!`.

- **It is valid where Julia holds it.** A map's last key, a walk to a list's
  end, a short string inside a pair or a path: all ten cases that were wrong
  read right (`intact after the return` in the table).
- **A `std::string` that is a direct member reads as a `String`**, since
  2026-12-04: the `first` of a `std::pair<std::string, int>`, and the member
  of a library's own record, read from the object where it is (`p.first` on
  the held object; `RepliBuild.member(q, :name)` through a pointer). A string
  inside an `optional` reads as a `String` too now, and a `path` is one.
- **It is ended, once.** Of two `unique_ptr`s returned and dropped, both
  objects are deleted after a collection.
- **By value, C++ copies or moves.** A `shared_ptr` passed by value twice
  leaves the use count at 1 and the caller's pointer whole; a `unique_ptr`
  passed by value is deleted when the call returns and is spent, and passing
  it again is an `ArgumentError`.
- **A smart pointer goes where the object it owns is taken**, by pointer or by
  `const&`, and `RepliBuild.pointee(s)` is that object's address.
- **A `std::shared_ptr` or `std::unique_ptr` is made from Julia** for a class with
  virtual functions implemented in Julia (`M.ManagedSShape(sides = f)`). For any
  other class only the library makes one.
- **Nothing reads what is inside** a `std::any` or a `std::stack` from Julia, and a
  `std::unique_ptr<int[]>` is the bytes of its pointer: that is why these cells say
  OPAQUE and not WORKS. A record's fields do read,
  where it has them: a `std::weak_ptr`'s object pointer, a `std::pair`'s `second`.

**A returned `std::vector<std::unique_ptr<T>>` is held and ended once**, like any
type C++ can move and not copy: its objects are deleted when Julia lets go of
it, and `RepliBuild.elements` reads it in place. It is not converted to a Julia
value. (In the first measurement of 2026-12-25 it came back as its bytes and
its objects were never deleted.)

**Where it does not reach.** The build asks its compiler about each type in
a unit of its own, and that unit has to be able to name the type. A class
defined in a source file cannot be included, so a `std::unique_ptr` or
`std::shared_ptr` to one keeps the old behaviour: bytes that nothing ends.
The two smart-pointer libraries here declare their classes in a header, as
a library does, for that reason.

The other eight OPAQUE cases are not held objects. Seven are addresses the library
hands out, which pass where the type is taken: a `std::atomic<int>&`, a
`std::mutex&`, a `std::ostringstream*`, `std::cout`, a `std::string*`, a
`std::string&` and a `std::vector<int>&` (the last is read with
`RepliBuild.elements`). The eighth is a record defined in a source file, returned by
value, whose string is bytes.

### Bound, and nothing to pass

The twelve NO WAY cases. Eleven are types nothing makes from Julia; an object of one
comes from the library:

- a `std::any` that holds a value (an empty one can be made);
- a `std::atomic<int>` and a `std::mutex`;
- a `std::error_code`: its category is a pointer only the library has;
- a `std::stack`;
- a `std::shared_ptr` or a `std::unique_ptr` to a class with no virtual functions
  (three cases);
- a `std::optional<std::string>`, a `std::variant<int, double>` and a
  `std::variant<int, std::string>` that last after the call. For the length of a
  call the Julia value goes in.

The twelfth is a `std::function` member, which reads as bytes.

One more needs a step by hand:

- **A `std::ostream&` does not take a `std::ostringstream*`** until the pointer
  is converted by hand.

(`std::variant` and `std::istream` by reference were here, and take Julia values
since; so were the lasting string streams at a reference to their own class.)

### Refused

No function is refused any more: a `std::variant<int, double>` and a fixed-extent
`std::span` by value were, and take Julia values since the third measurement of
2026-12-25. The four REFUSED cases are:

- **Writing three members** ("Members of a live object"): a `std::string_view`, which
  would go on pointing at the Julia string; a `std::shared_ptr`, since an assignment
  cannot say which side owns the object; and a `const int`.
- **`RepliBuild.exception_object` for a class only a source file declares**: the build
  cannot name the class.

### The three errors

None is a wrong call: each is a `MethodError` or an `ArgumentError` raised in
Julia before or after C++ ran, and each is a gap listed above.

- **`std::map<std::string, int>`, made from Julia**: `m["one"] = 1` is a
  `MethodError`. The constructor function gives a map whose key type is
  `Ptr{Cvoid}` ("Works through a container object").
- **A `std::ostringstream*` at a `std::ostream&`** is a `MethodError`: the
  wrapper does not know the one derives from the other ("Bound, and nothing
  to pass").
- **An empty `create_std_basic_string_char()` read back** is an
  `ArgumentError`: it is zeroed memory, not a constructed string ("Works
  through a container object").
(A smart pointer at a `const&` to its object, and a `std::array` member read as
a tuple, were errors in the first measurement of 2026-12-25 and work since.)

### Exceptions

A `std::runtime_error`, a `std::out_of_range`, a class derived from
`std::exception` and a thrown `int` each arrive as a Julia `CxxException`, the
first three with the C++ message, and the next call works. Measured since
2026-12-25: `e.type` is the class that was thrown (`"int"` for the last), and
`RepliBuild.exception_object(e, M.CodedError)` is the thrown object, as its own
class or as a base of it, with its members and methods.

### Fixed since the first measurement

Found on 2026-11-23. Everything here but the last item of the first list
reaches a library when it is rebuilt.

- **`std::vector<bool>` returned by value killed the process.** The wrapper
  gave it the 24 bytes of a `std::vector<T>`; it is 40. The size now comes
  from the DWARF.
- **`std::unique_ptr<T[]>` returned by value was called as a return in a
  register**, with no hidden return pointer: it killed the process or threw
  `std::bad_alloc`. It is now built in the caller's buffer.
- **`std::function` by value was refused.** It takes a pointer to one, and
  refuses anything else before any C++ runs.
- **A reference to a smart pointer refused the bytes one is returned as**
  (`sp_read(Ref(sp_make(5)))`, the manual's way for a returned container),
  and a `std::function*` the library returned came back untyped and was
  refused where a `const std::function&` is taken. Both pass since
  2026-11-24, with no rebuild.

Fixed on 2026-11-27, by the ownership change:

- **A value that points into itself was not valid in Julia's hands.** It was
  built in a buffer and its bytes were then copied into a Julia value. A
  `std::list`, `std::map`, `std::set` and `std::unordered_map` keep a pointer
  to a marker inside themselves, and a short `std::string` keeps its
  characters inside itself. Lookups happened to work; a map's last key read
  as 0 where it is 3; a walk of the list would not end.
- **Nothing ended it**, and a by-value pass lent the caller's bytes where C++
  copies or moves.

Fixed on 2026-12-02:

- **Nothing made a `std::function`**, a Julia function was a `MethodError`
  where one is taken, and one returned by value was refused. Seven cases
  were NOT TAKEN, one REFUSED, one NO WAY and one a handle that could not be
  called; all work now. Reaches a library when it is rebuilt.

### Seen in passing

- A function returning a type that holds a `std::string` is named
  `<name>_abi_cxx11` (documented in the manual).
- The wrapper's namespace takes the C++ library's own enums: the six-function
  chrono library exports 100 names, 78 of them `std::errc`'s enumerators.
  The vector library exports ten `std::move_iterator<…>::base` functions.

## The measurement

Measured 2026-12-25 with RepliBuild 5.0.0 on Julia 1.13.5 by `test/tools/cpp_type_matrix.jl`, on x86_64-linux-gnu. Probe libraries compiled with `-std=c++20 -O1 -fPIC -fstandalone-debug`; thunks compiled when the wrapper loads.

393 cases: 360 works, 11 opaque, 3 not taken, 4 refused, 12 no way, 3 error.

| Type | make | pass by value | pass by reference | return by value | return by reference | other |
|:--|:--|:--|:--|:--|:--|:--|
| `std::any` | WORKS | WORKS | WORKS | OPAQUE |  | make (holding a value): NO WAY |
| `std::array<int, 4>` | WORKS | WORKS | WORKS | WORKS |  | takes a Julia Tuple: WORKS |
| `std::array<double, 3>` | WORKS | WORKS |  | WORKS | WORKS |  |
| `std::vector<std::array<double, 2>>` |  |  | WORKS | WORKS |  |  |
| `std::atomic<int>` | NO WAY |  | WORKS |  | OPAQUE |  |
| `std::mutex` | NO WAY |  | WORKS |  | OPAQUE |  |
| `std::chrono::milliseconds` | WORKS | WORKS | WORKS | WORKS |  |  |
| `std::chrono::duration<double>` | WORKS |  |  |  |  |  |
| `std::chrono::system_clock::time_point` | WORKS | WORKS |  | WORKS |  |  |
| `std::complex<double>` | WORKS | WORKS | WORKS | WORKS |  | takes a Julia Complex: WORKS; a double parameter takes an Integer: WORKS |
| `std::complex<float>` | WORKS |  |  | WORKS |  |  |
| `std::vector<std::complex<double>>` |  |  | WORKS | WORKS |  | takes a Julia Vector: WORKS |
| `std::runtime_error` |  |  |  |  |  | thrown: WORKS; the next call after a throw: WORKS |
| `std::out_of_range` |  |  |  |  |  | thrown: WORKS; the class and the message: WORKS |
| `a class derived from std::exception` |  |  |  |  |  | thrown: WORKS; the thrown object: REFUSED |
| `int (not a std::exception)` |  |  |  |  |  | thrown: WORKS; the class and the message: WORKS |
| `the library's own exception class` |  |  |  |  |  | thrown: WORKS; the thrown object: WORKS; the thrown object, caught as its base: WORKS |
| `std::error_code` | NO WAY | WORKS |  | WORKS |  |  |
| `std::function<int(int)>` | WORKS | WORKS | WORKS | WORKS | WORKS | make, then called from Julia: WORKS; takes a Julia function: WORKS; takes a @cfunction: NOT TAKEN; takes a closure: WORKS; takes an untyped pointer: NOT TAKEN; kept by the library, called later: WORKS; a Julia error in it: WORKS; an empty one, called: WORKS |
| `std::function<void(int)>` |  |  | WORKS |  |  |  |
| `std::function<double(double, double)>` |  |  | WORKS |  |  |  |
| `std::function<std::string(const std::string&)>` |  |  | WORKS | WORKS |  |  |
| `std::function<void(std::string&)> (the string is written)` |  |  | WORKS |  |  |  |
| `int (*)(int) (a plain function pointer)` | WORKS |  |  |  |  | takes a Julia function: NOT TAKEN |
| `std::initializer_list<int>` | WORKS | WORKS | WORKS |  |  | takes a Julia Vector: WORKS; takes a Julia Tuple: WORKS |
| `std::initializer_list<double>` |  | WORKS |  |  |  | takes a Julia Vector: WORKS |
| `std::initializer_list<std::string>` |  | WORKS |  |  |  |  |
| `std::initializer_list<std::initializer_list<int>>` |  | WORKS |  |  |  |  |
| `std::initializer_list<std::pair<const std::string, int>>` |  | WORKS |  |  |  |  |
| `std::initializer_list<std::shared_ptr<IBox>>` |  | WORKS |  |  |  |  |
| `std::initializer_list<std::complex<double>>` |  | WORKS |  |  |  |  |
| `a class made from a list, Bag{10, 20}` | WORKS |  |  |  |  |  |
| `std::map<int, int>` | WORKS | WORKS | WORKS | WORKS | WORKS | takes a Julia Dict: WORKS; intact after the return: WORKS; read in place: WORKS |
| `std::map<std::string, int>` | ERROR, WORKS |  | WORKS | WORKS |  | kept by the library, called later: WORKS; read in place: WORKS |
| `std::unordered_map<int, int>` | WORKS |  | WORKS | WORKS |  | intact after the return: WORKS |
| `std::set<int>` | WORKS |  | WORKS | WORKS |  | intact after the return: WORKS; read in place: WORKS |
| `std::multimap<std::string, int>` |  |  | WORKS | WORKS |  |  |
| `std::multiset<int>` |  |  | WORKS | WORKS |  |  |
| `std::unordered_set<std::string>` |  |  | WORKS | WORKS |  |  |
| `std::map<std::string, std::vector<int>>` |  |  | WORKS | WORKS |  |  |
| `a int member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a enum class member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a double[3] member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::string member` |  |  |  |  |  | read: WORKS; written: WORKS; its address: WORKS |
| `a std::string_view member` |  |  |  |  |  | read: WORKS; written: REFUSED |
| `a std::vector<int> member` |  |  |  |  |  | read: WORKS; written: WORKS; read in place: WORKS; its address: WORKS; through the library's pointer: WORKS |
| `a std::vector<std::string> member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::vector<Part> member` |  |  |  |  |  | read: WORKS; written: WORKS; read in place: WORKS |
| `a std::map<std::string, int> member` |  |  |  |  |  | read: WORKS; written: WORKS; read in place: WORKS |
| `a std::set<int> member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::deque<int> member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::optional<std::string> member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::variant<int, std::string> member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::array<int, 3> member` |  |  |  |  |  | read: WORKS; written: WORKS; takes a Julia Tuple: WORKS |
| `a std::complex<double> member` |  |  |  |  |  | read: WORKS; written: WORKS; takes a Julia Complex: WORKS |
| `a std::pair<int, double> member` |  |  |  |  |  | written: WORKS; takes a Julia Pair: WORKS; read: WORKS |
| `a std::pair<std::string, int> member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::tuple<int, std::string> member` |  |  |  |  |  | read: WORKS |
| `a std::vector<bool> member` |  |  |  |  |  | read: WORKS |
| `a std::wstring member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::function<int(int)> member` |  |  |  |  |  | read: NO WAY |
| `a std::shared_ptr<Part> member` |  |  |  |  |  | read: WORKS; written: REFUSED |
| `a struct member, and what is in it` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::atomic<int> member` |  |  |  |  |  | read: WORKS; written: WORKS |
| `a std::unique_ptr<Part> member` |  |  |  |  |  | read: WORKS |
| `a std::vector<std::unique_ptr<Part>> member` |  |  |  |  |  | read in place: WORKS |
| `a std::mutex member` |  |  |  |  |  | its address: WORKS |
| `a const int member` |  |  |  |  |  | read: WORKS; written: REFUSED |
| `a Part& member` |  |  |  |  |  | its address: WORKS |
| `std::optional<int>` | WORKS | WORKS | WORKS | WORKS |  | a Julia value: WORKS |
| `std::optional<double>` |  |  |  | WORKS |  |  |
| `std::optional<std::string>` |  |  | WORKS | WORKS |  | intact after the return: WORKS; make (one that lasts): NO WAY |
| `std::optional<std::vector<int>>` |  |  | WORKS | WORKS |  |  |
| `std::pair<int, double>` | WORKS | WORKS | WORKS | WORKS |  | takes a Julia Pair or Tuple: WORKS |
| `std::pair<std::string, int>` |  |  |  | WORKS |  | intact after the return: WORKS |
| `std::tuple<int, double, char>` | WORKS | WORKS | WORKS | WORKS |  | takes a Julia Tuple: WORKS |
| `std::vector<std::pair<std::string, int>>` |  |  | WORKS | WORKS |  |  |
| `std::vector<std::tuple<int, double, std::string>>` |  |  | WORKS | WORKS |  |  |
| `std::filesystem::path` | WORKS | WORKS | WORKS | WORKS |  | takes a Julia String: WORKS; intact after the return: WORKS |
| `std::deque<int>` | WORKS | WORKS | WORKS | WORKS |  | kept by the library, called later: WORKS; read in place: WORKS |
| `std::list<int>` | WORKS |  | WORKS | WORKS |  | intact after the return: WORKS |
| `std::list<std::string>` |  |  | WORKS | WORKS |  |  |
| `std::forward_list<int>` |  |  | WORKS | WORKS |  |  |
| `std::stack<int>` | NO WAY |  | WORKS | OPAQUE |  |  |
| `a sequence class of the library's own (Ring)` | WORKS |  | WORKS | WORKS |  |  |
| `std::bitset<8>` | WORKS | WORKS |  | WORKS |  |  |
| `std::shared_ptr<SNode>` | NO WAY | WORKS | WORKS | WORKS |  | use count after a by-value pass: WORKS; copied and ended by Julia: WORKS; pass where the object is taken: WORKS; pass where the object is taken by reference: WORKS; an empty one: WORKS |
| `std::weak_ptr<SNode>` |  |  | WORKS | WORKS |  |  |
| `std::vector<std::shared_ptr<SNode>>` |  |  | WORKS | WORKS |  |  |
| `std::shared_ptr<SShape> (a class with virtual functions)` | WORKS |  | WORKS |  |  |  |
| `std::span<const int>` | WORKS | WORKS | WORKS |  |  | takes a Julia Vector: WORKS |
| `std::span<int>` |  | WORKS |  | WORKS |  | takes a Julia Vector: WORKS |
| `std::span<const int, 3> (fixed extent)` |  | WORKS | WORKS |  |  |  |
| `std::ostringstream` | WORKS |  | WORKS |  | OPAQUE |  |
| `std::ostream` |  |  | ERROR, WORKS |  | OPAQUE, WORKS | takes a Julia IO: WORKS; kept by the library, called later: WORKS |
| `std::istream` | WORKS |  | WORKS |  |  |  |
| `std::istringstream` |  |  | WORKS |  |  |  |
| `std::string` | WORKS | WORKS | WORKS | WORKS | WORKS, OPAQUE | kept by the library, called later: WORKS |
| `std::string& (written by the function)` | WORKS | WORKS | WORKS |  |  | an empty CppString reads back as "": ERROR; takes a Julia String: WORKS |
| `a record with a std::string member` |  |  |  | OPAQUE | WORKS | written from Julia: WORKS |
| `std::string_view` | WORKS | WORKS | WORKS | WORKS | WORKS | takes a Julia String: WORKS |
| `std::vector<std::string_view>` |  |  | WORKS | WORKS |  | takes a Julia Vector: WORKS |
| `std::unique_ptr<UNode>` | NO WAY | WORKS | WORKS | WORKS |  | pass where the object is taken: WORKS |
| `std::unique_ptr<UCounted> (counts live objects)` | NO WAY |  |  |  |  | ended by Julia: WORKS; ended by release!: WORKS; ended by a by-value pass: WORKS |
| `std::unique_ptr<int[]>` |  |  |  | OPAQUE |  |  |
| `std::unique_ptr<UShape> (a class with virtual functions)` | WORKS |  |  |  |  |  |
| `std::vector<std::unique_ptr<UCounted>>` |  |  |  | WORKS |  | ended by Julia: WORKS |
| `std::variant<int, double>` |  | WORKS | WORKS | WORKS |  | make (one that lasts): NO WAY |
| `std::variant<int, std::string>` |  | WORKS | WORKS | WORKS |  | make (one that lasts): NO WAY |
| `std::vector<int>` | WORKS | WORKS | WORKS | WORKS | WORKS, OPAQUE | takes a Julia Vector: WORKS; kept by the library, called later: WORKS; read in place: WORKS |
| `std::vector<double>` | WORKS |  | WORKS | WORKS |  |  |
| `std::vector<P2> (a library struct)` | WORKS |  | WORKS | WORKS |  |  |
| `std::vector<std::string>` | WORKS |  | WORKS | WORKS |  |  |
| `std::vector<std::vector<int>>` | WORKS |  | WORKS | WORKS |  |  |
| `std::vector<bool>` | WORKS | WORKS |  | WORKS |  | takes a Julia Vector: WORKS |
| `std::vector<Hue> (an enum)` |  |  | WORKS | WORKS |  |  |
| `std::vector<VTok> (a class with a destructor)` |  |  | WORKS | WORKS |  | ended by Julia: WORKS |
| `std::wstring` | WORKS |  | WORKS | WORKS |  | takes a Julia String: WORKS; intact after the return: WORKS |
| `std::u16string` |  |  |  | WORKS |  | intact after the return: WORKS |
| `std::u8string` |  |  |  | WORKS |  |  |

`make` is a value made from Julia with no function of the library making it. A cell with two words had two cases; every case is listed below with what was tried.

- **WORKS**: called from Julia with what a wrapper's user has, and the answer is the library's.
- **OPAQUE**: it crosses and the library reads it right, and the wrapper gives Julia no way to read or build what is inside: raw bytes or a pointer.
- **NOT TAKEN**: a plain Julia value of the natural type is refused there for its type (a `MethodError`, or an `ArgumentError` for a member); the wrapper's own type is needed.
- **REFUSED**: the wrapper refuses the call and says why.
- **NO WAY**: the function is bound, and nothing a wrapper gives can be passed to it, or what it returns cannot be used.
- **WRONG**: it ran and the answer is not the library's.
- **ERROR**: it threw something that is not a stated refusal.
- **ABSENT**: the wrapper has no such function.
- **CRASH**: the process died in the call, or never came back.

## Every case

### any

- `std::any`, make: **WORKS** — an empty one: `M.any()`, all zero
- `std::any`, make (holding a value): **NO WAY** — no maker in the wrapper; the struct is 16 bytes with no field for a value; the library's `any_int` is the way
- `std::any`, return by value: **OPAQUE** — the C++ object, a RepliBuild.CxxObjects.Owned{any}; what it holds is read only through the library
- `std::any`, pass by reference: **WORKS** — Ref of the returned struct
- `std::any`, pass by value: **WORKS** — passed twice

### array

- `std::array<int, 4>`, make: **WORKS** — a Julia tuple
- `std::array<int, 4>`, make: **WORKS** — the struct, from a tuple
- `std::array<int, 4>`, takes a Julia Tuple: **WORKS** — an NTuple{4,Cint}
- `std::array<int, 4>`, pass by value: **WORKS**
- `std::array<int, 4>`, pass by reference: **WORKS** — const&, a tuple
- `std::array<int, 4>`, pass by reference: **WORKS** — const&, a Ref of the struct
- `std::array<int, 4>`, pass by reference: **WORKS** — the library writes through a Ref of the tuple
- `std::array<int, 4>`, pass by reference: **WORKS** — the library writes through a Ref of the struct
- `std::array<int, 4>`, return by value: **WORKS** — a Julia tuple
- `std::array<int, 4>`, return by value: **WORKS** — the struct, under `arr_make_struct`
- `std::array<double, 3>`, make: **WORKS**
- `std::array<double, 3>`, pass by value: **WORKS** — a Julia tuple
- `std::array<double, 3>`, pass by value: **WORKS** — the struct
- `std::array<double, 3>`, return by value: **WORKS** — a Julia tuple
- `std::array<double, 3>`, return by reference: **WORKS** — const std::array<double, 3>& is a Julia tuple; `arrd_kept_ptr` is the address
- `std::vector<std::array<double, 2>>`, pass by reference: **WORKS** — a Vector of tuples
- `std::vector<std::array<double, 2>>`, return by value: **WORKS** — a Vector of tuples

### atomic_mutex

- `std::atomic<int>`, make: **NO WAY** — no maker in the wrapper; `M.atomic_int()` is an empty struct
- `std::atomic<int>`, return by reference: **OPAQUE** — a Ptr{atomic_int}: the library counts through it, and Julia cannot read the value
- `std::atomic<int>`, pass by reference: **WORKS** — the pointer the library returned
- `std::mutex`, make: **NO WAY** — no maker in the wrapper; `M.mutex()` is an empty struct
- `std::mutex`, return by reference: **OPAQUE** — a Ptr{mutex}
- `std::mutex`, pass by reference: **WORKS** — locked and released twice

### chrono

- `std::chrono::milliseconds`, make: **WORKS** — the struct's one field, the count
- `std::chrono::milliseconds`, pass by value: **WORKS**
- `std::chrono::milliseconds`, pass by reference: **WORKS**
- `std::chrono::milliseconds`, return by value: **WORKS** — read from the field `_r`
- `std::chrono::duration<double>`, make: **WORKS**
- `std::chrono::system_clock::time_point`, return by value: **WORKS** — nanoseconds, two fields deep
- `std::chrono::system_clock::time_point`, pass by value: **WORKS**
- `std::chrono::system_clock::time_point`, make: **WORKS** — struct of a struct of the count

### complex

- `std::complex<double>`, make: **WORKS** — the struct, from a ComplexF64
- `std::complex<double>`, takes a Julia Complex: **WORKS** — a ComplexF64
- `std::complex<double>`, pass by value: **WORKS**
- `std::complex<double>`, pass by reference: **WORKS**
- `std::complex<double>`, return by value: **WORKS** — a ComplexF64 in the field `_M_value`
- `std::complex<double>`, a double parameter takes an Integer: **WORKS** — an Int where C++ takes a double
- `std::complex<float>`, make: **WORKS**
- `std::complex<float>`, return by value: **WORKS**
- `std::vector<std::complex<double>>`, takes a Julia Vector: **WORKS** — a Vector{ComplexF64}
- `std::vector<std::complex<double>>`, pass by reference: **WORKS** — a Vector of the wrapper's struct
- `std::vector<std::complex<double>>`, return by value: **WORKS** — a Vector{complex_double}; each number in the struct's field `_M_value`

### exception

- `std::runtime_error`, thrown: **WORKS** — a Julia CxxException carrying the C++ message
- `std::out_of_range`, thrown: **WORKS** — a Julia CxxException carrying the C++ message
- `a class derived from std::exception`, thrown: **WORKS** — a Julia CxxException carrying the C++ message
- `int (not a std::exception)`, thrown: **WORKS** — a Julia CxxException: C++ exception: int: unknown C++ exception (it is no std::exception, so it has no what())
- `std::runtime_error`, the next call after a throw: **WORKS**
- `std::out_of_range`, the class and the message: **WORKS** — `e.type` and `e.message`
- `int (not a std::exception)`, the class and the message: **WORKS** — `e.type`; the message: unknown C++ exception (it is no std::exception, so it has no what())
- `the library's own exception class`, thrown: **WORKS** — `e.type` and `e.message`
- `the library's own exception class`, the thrown object: **WORKS** — `RepliBuild.exception_object(e, M.CodedError)`: a member and a method
- `the library's own exception class`, the thrown object, caught as its base: **WORKS** — a derived class's object as either class; `nothing` for a class it is not
- `a class derived from std::exception`, the thrown object: **REFUSED** — the class is declared in a source file: ArgumentError: a C++ exception cannot be seen as a `Main.TmException.MyError`: the build could not compile the function that sees an exception as a C++ `MyError`: no header declares it
- `std::error_code`, return by value: **WORKS** — the value is a field; the category is a pointer
- `std::error_code`, pass by value: **WORKS**
- `std::error_code`, make: **NO WAY** — the category is a pointer only the library can supply; the value of a code the library returned can be changed with setproperties (12 reads back)

### function

- `std::function<int(int)>`, make: **WORKS** — `M.function_int_int(f)` from a Julia function, passed by reference and by value
- `std::function<int(int)>`, make, then called from Julia: **WORKS** — the object `M.function_int_int(f)` made, called with call syntax
- `std::function<int(int)>`, takes a Julia function: **WORKS** — a Julia function, by reference
- `std::function<int(int)>`, takes a Julia function: **WORKS** — a Julia function, by value
- `std::function<int(int)>`, takes a @cfunction: **NOT TAKEN** — a @cfunction pointer: no method pointer_arg(::DataType, ::Ptr{Nothing})
- `std::function<int(int)>`, takes a closure: **WORKS** — a closure, by reference
- `std::function<int(int)>`, return by reference: **WORKS** — one the library owns comes back as a Ptr{function_int_int}, and is called from Julia
- `std::function<int(int)>`, pass by value: **WORKS** — a pointer to one the library owns, passed twice; no copy is made
- `std::function<int(int)>`, pass by reference: **WORKS** — the pointer as the library returned it
- `std::function<int(int)>`, takes an untyped pointer: **NOT TAKEN** — a Ptr{Cvoid} to one the library owns: no method pointer_arg(::DataType, ::Ptr{Nothing})
- `std::function<int(int)>`, return by value: **WORKS** — held where C++ built it, called from Julia and passed back
- `std::function<int(int)>`, kept by the library, called later: **WORKS** — a closure the library stored, called after a collection
- `std::function<int(int)>`, a Julia error in it: **WORKS** — the error the Julia function threw comes back from the call
- `std::function<int(int)>`, an empty one, called: **WORKS** — a Julia exception naming bad_function_call, not the end of the process
- `std::function<void(int)>`, pass by reference: **WORKS** — a Julia function
- `std::function<double(double, double)>`, pass by reference: **WORKS** — a Julia function
- `std::function<std::string(const std::string&)>`, pass by reference: **WORKS** — a Julia function given a String, which gives one back
- `std::function<std::string(const std::string&)>`, return by value: **WORKS** — held where C++ built it; called from Julia with a String, a String comes back
- `std::function<void(std::string&)> (the string is written)`, pass by reference: **WORKS** — a Julia function given the string's address, which the library's own function writes through
- `int (*)(int) (a plain function pointer)`, make: **WORKS** — @cfunction
- `int (*)(int) (a plain function pointer)`, takes a Julia function: **NOT TAKEN** — a Julia function: no method pointer_arg(::DataType, ::typeof(twice))

### initializer_list

- `std::initializer_list<int>`, make: **WORKS** — built by hand from pointer(v) and its length; the caller keeps the Vector alive
- `std::initializer_list<int>`, takes a Julia Vector: **WORKS** — a Vector{Cint}
- `std::initializer_list<int>`, pass by value: **WORKS**
- `std::initializer_list<int>`, pass by reference: **WORKS**
- `std::initializer_list<double>`, pass by value: **WORKS**
- `std::initializer_list<int>`, takes a Julia Tuple: **WORKS** — a tuple, by value and by reference
- `std::initializer_list<double>`, takes a Julia Vector: **WORKS** — a Vector{Float64}
- `std::initializer_list<std::string>`, pass by value: **WORKS** — a Vector{String}, a tuple of strings
- `std::initializer_list<std::initializer_list<int>>`, pass by value: **WORKS** — vectors in a vector, of any lengths
- `std::initializer_list<std::pair<const std::string, int>>`, pass by value: **WORKS** — Pairs, as a C++ map is written
- `std::initializer_list<std::shared_ptr<IBox>>`, pass by value: **WORKS** — objects the library returned, which stay the caller's
- `std::initializer_list<std::complex<double>>`, pass by value: **WORKS** — a Vector of Julia Complex
- `a class made from a list, Bag{10, 20}`, make: **WORKS** — `M.ManagedBag((10, 20))`

### map

- `std::map<int, int>`, make: **WORKS** — create_std_map_int_int(), setindex!, getindex, haskey
- `std::map<int, int>`, takes a Julia Dict: **WORKS** — a Dict{Cint,Cint}
- `std::map<int, int>`, pass by reference: **WORKS** — a CppMap
- `std::map<int, int>`, pass by value: **WORKS** — a CppMap, passed twice
- `std::map<int, int>`, return by value: **WORKS** — a Dict
- `std::map<int, int>`, intact after the return: **WORKS**
- `std::map<int, int>`, pass by value: **WORKS** — a Dict{Int,Int}
- `std::map<int, int>`, pass by reference: **WORKS** — std::map<int, int>& the library writes: the caller's Dict holds what it left
- `std::map<int, int>`, return by reference: **WORKS** — const std::map<int, int>& is a Dict; `map_kept_ptr` is the address
- `std::map<int, int>`, read in place: **WORKS** — `RepliBuild.elements(M.map_make_held(4))`: lookup, and the keys in C++'s order
- `std::map<std::string, int>`, make: **ERROR** — MethodError: no method convert(::DataType, ::String)
- `std::map<std::string, int>`, make: **WORKS** — `M.std_map_std_string_int(Dict(…))`
- `std::map<std::string, int>`, kept by the library, called later: **WORKS** — one a maker made: the library keeps its address
- `std::map<std::string, int>`, read in place: **WORKS** — `RepliBuild.elements` of the held map
- `std::map<std::string, int>`, return by value: **WORKS** — a Dict with String keys
- `std::map<std::string, int>`, pass by reference: **WORKS** — a Dict{String,Int}
- `std::unordered_map<int, int>`, make: **WORKS** — create_std_unordered_map_int_int()
- `std::unordered_map<int, int>`, return by value: **WORKS** — a Dict
- `std::unordered_map<int, int>`, pass by reference: **WORKS** — a Dict{Int,Int}
- `std::unordered_map<int, int>`, intact after the return: **WORKS**
- `std::set<int>`, make: **WORKS** — `M.std_set_int([4, 6])`: one that lasts, and that the library writes into
- `std::set<int>`, return by value: **WORKS** — a Set
- `std::set<int>`, pass by reference: **WORKS** — a Set{Int}
- `std::set<int>`, intact after the return: **WORKS**
- `std::set<int>`, pass by reference: **WORKS** — std::set<int>& the library writes: the caller's Set holds what it left
- `std::set<int>`, read in place: **WORKS** — `RepliBuild.elements(M.set_make_held(4))`
- `std::multimap<std::string, int>`, return by value: **WORKS** — a Vector of Pairs, in C++'s order
- `std::multimap<std::string, int>`, pass by reference: **WORKS** — a Vector of Pairs, and a Dict
- `std::multiset<int>`, return by value: **WORKS** — a Vector, in C++'s order
- `std::multiset<int>`, pass by reference: **WORKS** — a Vector{Int}
- `std::unordered_set<std::string>`, return by value: **WORKS** — a Set{String}
- `std::unordered_set<std::string>`, pass by reference: **WORKS** — a Set{String}
- `std::map<std::string, std::vector<int>>`, return by value: **WORKS** — a Dict of Vectors
- `std::map<std::string, std::vector<int>>`, pass by reference: **WORKS** — a Dict of Vectors

### members

- `a int member`, read: **WORKS**
- `a int member`, written: **WORKS**
- `a enum class member`, read: **WORKS**
- `a enum class member`, written: **WORKS**
- `a double[3] member`, read: **WORKS** — a tuple
- `a double[3] member`, written: **WORKS** — from a tuple
- `a std::string member`, read: **WORKS**
- `a std::string member`, written: **WORKS**
- `a std::string_view member`, read: **WORKS** — a String
- `a std::string_view member`, written: **REFUSED** — ArgumentError: `view` of a C++ `Main.TmMembers.Record` cannot be written: it is a view of characters (a C++ `basic_string_view<char, std::char_traits<char> >`), which holds no text of its own: it would go on pointing at the Julia string's characters, which Julia may free once this call is over. Call a function of the library that sets it.
- `a std::vector<int> member`, read: **WORKS** — a Vector, a copy
- `a std::vector<int> member`, written: **WORKS** — from a range
- `a std::vector<std::string> member`, read: **WORKS**
- `a std::vector<std::string> member`, written: **WORKS**
- `a std::vector<Part> member`, read: **WORKS** — a Vector of the wrapper's struct
- `a std::vector<Part> member`, written: **WORKS** — a Vector of the wrapper's struct
- `a std::map<std::string, int> member`, read: **WORKS** — a Dict
- `a std::map<std::string, int> member`, written: **WORKS**
- `a std::set<int> member`, read: **WORKS** — a Set
- `a std::set<int> member`, written: **WORKS**
- `a std::deque<int> member`, read: **WORKS** — a Vector
- `a std::deque<int> member`, written: **WORKS**
- `a std::optional<std::string> member`, read: **WORKS**
- `a std::optional<std::string> member`, written: **WORKS** — `nothing`
- `a std::variant<int, std::string> member`, read: **WORKS** — the value it holds
- `a std::variant<int, std::string> member`, written: **WORKS**
- `a std::array<int, 3> member`, read: **WORKS** — a array_int_3UL, read through `convert(NTuple{3,Cint}, x)`
- `a std::array<int, 3> member`, written: **WORKS** — a array_int_3UL
- `a std::array<int, 3> member`, takes a Julia Tuple: **WORKS** — a Tuple{Int32, Int32, Int32}
- `a std::complex<double> member`, read: **WORKS** — a complex_double
- `a std::complex<double> member`, written: **WORKS** — the wrapper's struct, from a ComplexF64
- `a std::complex<double> member`, takes a Julia Complex: **WORKS** — a ComplexF64
- `a std::pair<int, double> member`, written: **WORKS** — the wrapper's struct
- `a std::pair<int, double> member`, takes a Julia Pair: **WORKS** — a Pair{Int32, Float64}
- `a std::pair<int, double> member`, read: **WORKS** — a pair_int_double
- `a std::pair<std::string, int> member`, read: **WORKS** — `member(r, :spr, :first)`
- `a std::pair<std::string, int> member`, written: **WORKS** — `setmember!(r, :spr, :first, "other")`
- `a std::tuple<int, std::string> member`, read: **WORKS** — one element at a time, by the library's internal field names, last first (`member(r, :tup, :_M_head_impl)`); `member(r, :tup)` is the wrapper's struct, not a Tuple
- `a std::vector<bool> member`, read: **WORKS**
- `a std::wstring member`, read: **WORKS** — a Julia String
- `a std::wstring member`, written: **WORKS** — `RepliBuild.setmember!`
- `a std::function<int(int)> member`, read: **NO WAY** — the manual: a std::function member reads as bytes: a NTuple{32, UInt8}
- `a std::shared_ptr<Part> member`, read: **WORKS** — a Ptr{Part}, the object it holds
- `a std::shared_ptr<Part> member`, written: **REFUSED** — ArgumentError: `shared` of a C++ `Main.TmMembers.Record` cannot be written: it is a smart pointer to a C++ `Part`, and which side then owns the object is not something an assignment from Julia can say. Call a function of the library that sets it.
- `a struct member, and what is in it`, read: **WORKS** — `member(r, :inner, :text)`
- `a struct member, and what is in it`, written: **WORKS** — `setmember!(r, :inner, :text, "new")`
- `a std::vector<int> member`, read in place: **WORKS** — `RepliBuild.elements(r, :numbers)`, written too
- `a std::vector<Part> member`, read in place: **WORKS**
- `a std::map<std::string, int> member`, read in place: **WORKS** — `RepliBuild.elements(r, :attrs)`
- `a std::string member`, its address: **WORKS** — `RepliBuild.memberptr(r, :name)`, at a std::string&
- `a std::vector<int> member`, its address: **WORKS** — a Ptr{Nothing}, at a const std::vector<int>&
- `a std::vector<int> member`, through the library's pointer: **WORKS** — a Ptr{Record}
- `a std::atomic<int> member`, read: **WORKS** — the value, loaded
- `a std::atomic<int> member`, written: **WORKS** — stored
- `a std::unique_ptr<Part> member`, read: **WORKS** — a Ptr{Part}, or `nothing` when empty
- `a std::vector<std::unique_ptr<Part>> member`, read in place: **WORKS** — `RepliBuild.elements(j, :many)`: a pointer to each object
- `a std::mutex member`, its address: **WORKS** — a Ptr{mutex}, at a std::mutex&
- `a const int member`, read: **WORKS**
- `a const int member`, written: **REFUSED** — ArgumentError: `fixed` of a C++ `Main.TmMembers.Job` cannot be written: C++ declares it `const`.
- `a Part& member`, its address: **WORKS** — what the reference refers to, a Ptr{Part}

### optional

- `std::optional<int>`, make: **WORKS** — an empty one: `M.optional_int()`, all zero
- `std::optional<int>`, a Julia value: **WORKS** — a number, or `nothing`
- `std::optional<int>`, pass by value: **WORKS**
- `std::optional<int>`, pass by reference: **WORKS**
- `std::optional<int>`, return by value: **WORKS** — a number, or `nothing`
- `std::optional<double>`, return by value: **WORKS**
- `std::optional<std::string>`, return by value: **WORKS** — a String, or `nothing`
- `std::optional<std::string>`, pass by reference: **WORKS** — a String, or `nothing`
- `std::optional<std::string>`, intact after the return: **WORKS**
- `std::optional<std::string>`, pass by reference: **WORKS** — std::optional<std::string>& the library writes: a Ref{Union{Nothing,String}}
- `std::optional<std::string>`, make (one that lasts): **NO WAY** — no maker in the wrapper; a Julia value goes in for the length of a call, and only the library's `opts_make_held` gives an object to keep
- `std::optional<std::vector<int>>`, return by value: **WORKS** — a Vector{Cint}, or `nothing`
- `std::optional<std::vector<int>>`, pass by reference: **WORKS** — a Vector, or `nothing`

### pair_tuple

- `std::pair<int, double>`, make: **WORKS** — `pair_int_double()` zeroed, then setproperties; the positional constructor also wants the padding field
- `std::pair<int, double>`, takes a Julia Pair or Tuple: **WORKS** — a Tuple{Cint,Float64}
- `std::pair<int, double>`, pass by value: **WORKS**
- `std::pair<int, double>`, pass by reference: **WORKS**
- `std::pair<int, double>`, return by value: **WORKS** — fields `first` and `second`
- `std::pair<std::string, int>`, return by value: **WORKS** — `second` is a field, and `first` reads as a Julia String from the held object
- `std::pair<std::string, int>`, intact after the return: **WORKS**
- `std::tuple<int, double, char>`, return by value: **WORKS** — the elements are fields in the order the library stores them (last first): _M_head_impl, _M_head_impl_1, _M_head_impl_2
- `std::tuple<int, double, char>`, make: **WORKS** — zeroed, then setproperties on the library's internal field names
- `std::tuple<int, double, char>`, takes a Julia Tuple: **WORKS** — a Tuple{Cint,Float64,Cchar}
- `std::tuple<int, double, char>`, pass by value: **WORKS**
- `std::tuple<int, double, char>`, pass by reference: **WORKS**
- `std::vector<std::pair<std::string, int>>`, return by value: **WORKS** — a Vector of Pairs
- `std::vector<std::pair<std::string, int>>`, pass by reference: **WORKS** — a Vector of Pairs
- `std::vector<std::tuple<int, double, std::string>>`, return by value: **WORKS** — a Vector of Tuples
- `std::vector<std::tuple<int, double, std::string>>`, pass by reference: **WORKS** — a Vector of Tuples

### path

- `std::filesystem::path`, make: **WORKS** — `M.std_filesystem_path(text)`, one that lasts
- `std::filesystem::path`, takes a Julia String: **WORKS** — a Julia String
- `std::filesystem::path`, return by value: **WORKS** — a Julia String; the C++ object under `_held`
- `std::filesystem::path`, pass by reference: **WORKS** — the object the library returned, whose text `String(p)` reads
- `std::filesystem::path`, pass by value: **WORKS** — and the std::string it returns is a Julia String
- `std::filesystem::path`, pass by value: **WORKS** — 68 characters
- `std::filesystem::path`, intact after the return: **WORKS**
- `std::filesystem::path`, return by value: **WORKS** — operator/ result

### sequence

- `std::deque<int>`, make: **WORKS** — `M.std_deque_int([1, 2, 3])`: one that lasts, and that the library writes into
- `std::deque<int>`, return by value: **WORKS** — a Vector
- `std::deque<int>`, pass by reference: **WORKS** — a Vector{Int}, and a range
- `std::deque<int>`, pass by value: **WORKS** — a Vector{Int}
- `std::deque<int>`, pass by reference: **WORKS** — std::deque<int>& the library writes: the caller's Vector holds what it left
- `std::deque<int>`, kept by the library, called later: **WORKS** — one a maker made: the library keeps its address
- `std::deque<int>`, read in place: **WORKS** — `RepliBuild.elements(M.dq_make_held(4))`
- `std::list<int>`, make: **WORKS** — `M.std_list_int([4, 5])`
- `std::list<int>`, intact after the return: **WORKS**
- `std::list<int>`, return by value: **WORKS** — a Vector
- `std::list<int>`, pass by reference: **WORKS** — a Vector{Int}
- `std::list<std::string>`, return by value: **WORKS** — a Vector{String}
- `std::list<std::string>`, pass by reference: **WORKS** — a Vector{String}
- `std::forward_list<int>`, return by value: **WORKS** — a Vector
- `std::forward_list<int>`, pass by reference: **WORKS** — a Vector{Int}
- `std::stack<int>`, make: **NO WAY** — no maker in the wrapper; the manual lists std::stack among what is not converted
- `std::stack<int>`, return by value: **OPAQUE** — the C++ object, a RepliBuild.CxxObjects.Owned{stack_int_std_deque_int_std_allocator_int}; its elements are read only through the library
- `std::stack<int>`, pass by reference: **WORKS** — the object the library returned
- `a sequence class of the library's own (Ring)`, make: **WORKS** — `M.make_Ring(1:3)`
- `a sequence class of the library's own (Ring)`, return by value: **WORKS** — a Vector
- `a sequence class of the library's own (Ring)`, pass by reference: **WORKS** — a Vector{Int}
- `std::bitset<8>`, make: **WORKS** — the struct's one field, a word
- `std::bitset<8>`, pass by value: **WORKS**
- `std::bitset<8>`, return by value: **WORKS** — read from the field `_M_w`

### shared_ptr

- `std::shared_ptr<SNode>`, make: **NO WAY** — no maker in the wrapper; the library's `sp_make` is the way
- `std::shared_ptr<SNode>`, return by value: **WORKS** — the C++ object, a RepliBuild.CxxObjects.Owned{NTuple{16, UInt8}}, held where C++ built it; `RepliBuild.pointee(r)` is the object it owns, a Ptr{SNode}
- `std::shared_ptr<SNode>`, pass by reference: **WORKS** — the object, and Ref(r) as the manual said while a container was its bytes
- `std::shared_ptr<SNode>`, pass by reference: **WORKS** — a hand-made Ptr{shared_ptr_SNode} to the object
- `std::shared_ptr<SNode>`, pass by value: **WORKS** — the object, passed twice: C++ copies it, and the caller keeps its own
- `std::shared_ptr<SNode>`, use count after a by-value pass: **WORKS**
- `std::shared_ptr<SNode>`, copied and ended by Julia: **WORKS** — copy(r) is a second owner; release!, or a collection, ends it
- `std::weak_ptr<SNode>`, return by value: **WORKS** — the C++ object, a RepliBuild.CxxObjects.Owned{weak_ptr_SNode}; the object pointer reads as a field
- `std::weak_ptr<SNode>`, pass by reference: **WORKS** — the returned object, and Ref of it
- `std::shared_ptr<SNode>`, pass where the object is taken: **WORKS** — the shared_ptr itself, at a const SNode*
- `std::shared_ptr<SNode>`, pass where the object is taken by reference: **WORKS** — the shared_ptr itself, at a const SNode&
- `std::shared_ptr<SNode>`, pass where the object is taken by reference: **WORKS** — `RepliBuild.pointee(r)`, at a const SNode&
- `std::shared_ptr<SNode>`, an empty one: **WORKS** — passes as a shared_ptr, and is an ArgumentError where the object is wanted
- `std::vector<std::shared_ptr<SNode>>`, return by value: **WORKS** — a Vector of shared_ptrs, each a second owner until the C++ vector is gone
- `std::vector<std::shared_ptr<SNode>>`, pass by reference: **WORKS** — a Vector of the objects the library returned; the caller keeps its own
- `std::shared_ptr<SShape> (a class with virtual functions)`, make: **WORKS** — `M.ManagedSShape(sides = f)`, implemented in Julia, given to a by-value shared_ptr
- `std::shared_ptr<SShape> (a class with virtual functions)`, pass by reference: **WORKS** — `RepliBuild.shared(object)`, passed by reference and by value

### span

- `std::span<const int>`, make: **WORKS** — built by hand: pointer(v), and the length inside a second struct; the caller keeps the Vector alive
- `std::span<const int>`, takes a Julia Vector: **WORKS** — a Vector{Cint}
- `std::span<const int>`, pass by value: **WORKS**
- `std::span<const int>`, pass by reference: **WORKS**
- `std::span<int>`, pass by value: **WORKS** — the library writes the Julia Vector's memory
- `std::span<int>`, return by value: **WORKS** — a Vector{Cint}, a copy
- `std::span<const int, 3> (fixed extent)`, pass by value: **WORKS** — a Vector of exactly 3; one of 2 is an ArgumentError
- `std::span<const int>`, pass by reference: **WORKS** — a Vector{Int} and a range, converted for the call
- `std::span<int>`, takes a Julia Vector: **WORKS** — a Vector{Cint}, which the library writes where it is
- `std::span<int>`, return by value: **WORKS** — the view itself, under `span_global_struct`: a pointer and a length
- `std::span<const int, 3> (fixed extent)`, pass by reference: **WORKS** — a Vector of exactly 3; one of 2 is an ArgumentError

### stream

- `std::ostringstream`, make: **WORKS** — `M.std_ostringstream()`: one that lasts, passed at a std::ostream& and read with `take!`
- `std::ostringstream`, return by reference: **OPAQUE** — a pointer, a Ptr{basic_ostringstream_char_std_char_traits_char_std_allocator_char}; its text is read through the library, as a Julia String
- `std::ostringstream`, pass by reference: **WORKS** — const std::ostringstream&, the pointer
- `std::ostringstream`, pass by reference: **WORKS** — the stream `M.std_ostringstream` made
- `std::ostream`, pass by reference: **ERROR** — MethodError: no method os_write(::Ptr{basic_ostringstream_char_std_char_traits_char_std_allocator_char}, ::Int64)
- `std::ostream`, pass by reference: **WORKS** — the pointer converted by hand: Ptr{basic_ostream_char_std_char_traits_char}(o)
- `std::ostream`, return by reference: **OPAQUE** — std::cout comes back as a Ptr{basic_ostream_char_std_char_traits_char}
- `std::istream`, pass by reference: **WORKS** — an IO, a String, bytes
- `std::istream`, make: **WORKS** — `M.std_istringstream("10 20")`: one that lasts, read on from call to call
- `std::ostream`, takes a Julia IO: **WORKS** — an IOBuffer
- `std::ostream`, takes a Julia IO: **WORKS** — an open file
- `std::ostream`, return by reference: **WORKS** — a function that returns the stream it was given returns the caller's IO
- `std::ostream`, kept by the library, called later: **WORKS** — a constructor that keeps the stream takes `M.std_ostringstream()`, and refuses an IO
- `std::istringstream`, pass by reference: **WORKS** — the stream `M.std_istringstream` made

### string

- `std::string`, make: **WORKS** — a Julia String is taken where a std::string is
- `std::string`, pass by value: **WORKS**
- `std::string`, pass by reference: **WORKS** — const std::string&
- `std::string`, return by value: **WORKS** — a Julia String
- `std::string`, return by value: **WORKS** — 100 characters
- `std::string`, return by reference: **WORKS** — const std::string& is a Julia String, read where the library keeps it
- `std::string`, return by reference: **WORKS** — `str_global_ptr`-style sibling: the library's own object, by its address
- `std::string`, return by reference: **OPAQUE** — std::string* comes back as a Ptr{Nothing}
- `std::string`, return by reference: **OPAQUE** — std::string&, not const, comes back as a Ptr{Nothing}
- `std::string`, kept by the library, called later: **WORKS** — `M.std_string(text)`, one that lasts
- `std::string& (written by the function)`, make: **WORKS** — `M.std_string("ab")`, which the library changes and Julia reads
- `std::string& (written by the function)`, make: **WORKS** — create_std_basic_string_char(), a CppString; filled by the library, read back with String(s)
- `std::string& (written by the function)`, an empty CppString reads back as "": **ERROR** — ArgumentError: cannot convert NULL to string
- `std::string& (written by the function)`, pass by reference: **WORKS** — through a CppString
- `std::string& (written by the function)`, takes a Julia String: **WORKS** — a `Ref` of a Julia String, which holds what the function left
- `std::string& (written by the function)`, pass by value: **WORKS** — a CppString, passed twice
- `a record with a std::string member`, return by reference: **WORKS** — a pointer to one the library owns: `RepliBuild.member(p, :name)` is a Julia String
- `a record with a std::string member`, return by value: **OPAQUE** — the record is defined in a source file, so the wrapper does not hold it: `name` is the string's bytes, a NTuple{32, UInt8}
- `a record with a std::string member`, written from Julia: **WORKS** — `RepliBuild.setmember!(p, :name, "new")`

### string_view

- `std::string_view`, make: **WORKS** — built by hand from pointer(s) and its length; the caller keeps the String alive
- `std::string_view`, takes a Julia String: **WORKS** — a Julia String
- `std::string_view`, takes a Julia String: **WORKS** — a Julia String, by reference, with a NUL inside, and a SubString
- `std::string_view`, pass by value: **WORKS**
- `std::string_view`, pass by reference: **WORKS**
- `std::string_view`, return by value: **WORKS** — a String; the view itself under `_struct`
- `std::string_view`, return by value: **WORKS** — a view into the caller's String, read as text
- `std::string_view`, return by reference: **WORKS** — const std::string_view& is a String
- `std::vector<std::string_view>`, return by value: **WORKS** — a Vector{String}; the C++ vector itself under `_held`
- `std::vector<std::string_view>`, takes a Julia Vector: **WORKS** — a Vector{String}
- `std::vector<std::string_view>`, pass by reference: **WORKS** — a Vector of views built by hand

### unique_ptr

- `std::unique_ptr<UNode>`, make: **NO WAY** — no maker in the wrapper; the library's `up_make` is the way
- `std::unique_ptr<UNode>`, return by value: **WORKS** — the C++ object, a RepliBuild.CxxObjects.Owned{NTuple{8, UInt8}}, held where C++ built it; `RepliBuild.pointee(r)` is the object it owns, a Ptr{UNode}
- `std::unique_ptr<UNode>`, pass by reference: **WORKS** — the object, and Ref(r) as the manual said while a container was its bytes
- `std::unique_ptr<UNode>`, pass by reference: **WORKS** — a hand-made Ptr{unique_ptr_UNode_std_default_delete_UNode} to the object
- `std::unique_ptr<UNode>`, pass by value: **WORKS** — moved, as C++ moves what it cannot copy: the object is spent, and passing it again is an ArgumentError
- `std::unique_ptr<UCounted> (counts live objects)`, ended by Julia: **WORKS** — both objects were deleted when Julia collected the two unique_ptrs
- `std::unique_ptr<UCounted> (counts live objects)`, ended by release!: **WORKS** — RepliBuild.release!(r) runs the destructor at once, and once
- `std::unique_ptr<UCounted> (counts live objects)`, ended by a by-value pass: **WORKS** — the object is deleted when the call returns, as in C++
- `std::unique_ptr<int[]>`, return by value: **OPAQUE** — the C++ object; its bytes are the pointer to the array
- `std::unique_ptr<UNode>`, pass where the object is taken: **WORKS** — the unique_ptr itself, at a const UNode*
- `std::unique_ptr<UCounted> (counts live objects)`, make: **NO WAY** — no maker, and an object made with `M.ManagedUCounted(5)` is not taken: ArgumentError: a `Main.TmUniquePtr.ManagedUCounted` cannot be given to a C++ `unique_ptr<UCounted, std::default_delete<UCounted> >` taken by value: the library has no function that would make one owning its object. Pass a smart pointer the library returned.
- `std::unique_ptr<UShape> (a class with virtual functions)`, make: **WORKS** — `M.ManagedUShape(sides = f)`, implemented in Julia, given to a by-value unique_ptr
- `std::vector<std::unique_ptr<UCounted>>`, return by value: **WORKS** — a RepliBuild.CxxObjects.Owned{NTuple{24, UInt8}}, held where C++ built it; `RepliBuild.elements(v)`: a pointer to each object
- `std::vector<std::unique_ptr<UCounted>>`, ended by Julia: **WORKS** — the three objects were deleted when Julia collected the vector

### variant

- `std::variant<int, double>`, make (one that lasts): **NO WAY** — no maker in the wrapper; a Julia value goes in for the length of a call, and only the library's `var_make_held` gives an object to keep
- `std::variant<int, double>`, return by value: **WORKS** — the value it holds
- `std::variant<int, double>`, pass by value: **WORKS** — an Int and a Float64
- `std::variant<int, double>`, pass by reference: **WORKS** — an Int and a Float64
- `std::variant<int, std::string>`, return by value: **WORKS** — the value it holds
- `std::variant<int, std::string>`, pass by reference: **WORKS** — an Int and a String
- `std::variant<int, std::string>`, pass by reference: **WORKS** — std::variant<int, std::string>& the library writes: a Ref{Union{Cint,String}}
- `std::variant<int, std::string>`, pass by value: **WORKS** — an Int and a String
- `std::variant<int, std::string>`, make (one that lasts): **NO WAY** — no maker in the wrapper; a Julia value goes in for the length of a call, and only the library's `vars_make_held` gives an object to keep

### vector

- `std::vector<int>`, make: **WORKS** — create_std_vector_int(), push!, indexing
- `std::vector<int>`, takes a Julia Vector: **WORKS** — a Vector{Cint}
- `std::vector<int>`, pass by reference: **WORKS** — const std::vector<int>&: a Vector{Cint}, a Vector{Int} (converted), an empty one; the elements are copied
- `std::vector<int>`, pass by reference: **WORKS** — const std::vector<int>&, a CppVector
- `std::vector<int>`, pass by reference: **WORKS** — std::vector<int>&&, a Vector{Cint}: the function takes the copy
- `std::vector<int>`, pass by reference: **WORKS** — std::vector<int>& the library grows: a CppVector, or the object a `_held` function returned
- `std::vector<int>`, pass by reference: **WORKS** — std::vector<int>& the library grows (an out-parameter): the caller's Vector{Cint} is written back after the call; a Vector{Int} too
- `std::vector<int>`, pass by value: **WORKS** — a CppVector, passed twice
- `std::vector<int>`, pass by value: **WORKS** — a Vector{Cint} and a range; the caller's vector is untouched
- `std::vector<int>`, return by value: **WORKS** — a Vector{Cint}, a copy of the elements; it passes back by value and by reference
- `std::vector<int>`, return by value: **WORKS** — `vec_make_held`: the C++ object, a RepliBuild.CxxObjects.Owned{NTuple{24, UInt8}}, which an out-parameter writes into
- `std::vector<int>`, return by reference: **WORKS** — const std::vector<int>&: a Vector{Cint}, a copy; `vec_kept_ptr` is the address
- `std::vector<int>`, return by reference: **OPAQUE** — std::vector<int>&: the address, a Ptr{_RB_AT_15{true}}; it passes where the type is taken
- `std::vector<int>`, make: **WORKS** — `M.std_vector_int([1, 2, 3])`: one that lasts, and that the library writes into
- `std::vector<int>`, kept by the library, called later: **WORKS** — one a maker made: the library keeps its address
- `std::vector<int>`, read in place: **WORKS** — `RepliBuild.elements(M.vec_make_held(4))`: indexed, written, and it follows the vector as it grows
- `std::vector<int>`, read in place: **WORKS** — `RepliBuild.elements` of the address a std::vector<int>& return gives
- `std::vector<double>`, make: **WORKS**
- `std::vector<double>`, pass by reference: **WORKS** — a Vector{Float64}, and a Vector{Int} converted
- `std::vector<double>`, return by value: **WORKS** — a Vector{Float64}
- `std::vector<P2> (a library struct)`, make: **WORKS**
- `std::vector<P2> (a library struct)`, pass by reference: **WORKS** — a Vector{P2} of the wrapper's struct
- `std::vector<P2> (a library struct)`, return by value: **WORKS** — a Vector{P2}
- `std::vector<std::string>`, make: **WORKS** — a Vector{String} is the value: no constructor function is needed
- `std::vector<std::string>`, pass by reference: **WORKS** — any vector of strings
- `std::vector<std::string>`, pass by reference: **WORKS** — std::vector<std::string>& the library fills: the caller's Vector{String}
- `std::vector<std::string>`, return by value: **WORKS** — a Vector{String}
- `std::vector<std::vector<int>>`, make: **WORKS** — a Vector of Vectors is the value: no constructor function is needed
- `std::vector<std::vector<int>>`, pass by reference: **WORKS** — std::vector<std::vector<int>>& the library fills: the caller's Vector{Vector{Cint}}
- `std::vector<std::vector<int>>`, return by value: **WORKS** — a Vector{Vector{Cint}}
- `std::vector<bool>`, make: **WORKS** — a Vector{Bool} is the value: no constructor function is needed
- `std::vector<bool>`, takes a Julia Vector: **WORKS** — a Vector{Bool}
- `std::vector<bool>`, return by value: **WORKS** — a Vector{Bool}
- `std::vector<bool>`, pass by value: **WORKS** — the object the library returned, passed twice
- `std::vector<Hue> (an enum)`, pass by reference: **WORKS** — values of the wrapper's enum, and integers
- `std::vector<Hue> (an enum)`, return by value: **WORKS** — values of the wrapper's enum
- `std::vector<VTok> (a class with a destructor)`, return by value: **WORKS** — a Vector of objects, each held by Julia
- `std::vector<VTok> (a class with a destructor)`, pass by reference: **WORKS** — a Vector of objects made with `M.ManagedVTok(4)`
- `std::vector<VTok> (a class with a destructor)`, ended by Julia: **WORKS** — each element is a copy of its own, ended once

### wide_string

- `std::wstring`, make: **WORKS** — `M.std_wstring(text)`, one that lasts
- `std::wstring`, takes a Julia String: **WORKS** — a Julia String
- `std::wstring`, return by value: **WORKS** — a Julia String; the C++ object under `_held`
- `std::wstring`, return by value: **WORKS** — 40 characters
- `std::wstring`, pass by reference: **WORKS** — Ref of the object the library returned
- `std::wstring`, intact after the return: **WORKS**
- `std::u16string`, return by value: **WORKS** — a Julia String, and one is taken
- `std::u16string`, intact after the return: **WORKS**
- `std::u8string`, return by value: **WORKS** — a Julia String

## What the coverage tool says of the same wrappers

`cpp_thunk_coverage.jl` counts a function as bound when the wrapper's code invokes its thunk. Whether a user has anything to pass it is the table above.

```
| Library | Bound / callable | % | Tier 3 | Tier 2 | Traps | Dropped | Expected | Excluded / earlier | Types f/b/u/o/i | Generator |
|---|---|---|---|---|---|---|---|---|---|---|
| tm_any | 3/3 | 100.0 | 0 | 3 | 0 | 0 | 0 |  | 0/1/1/0/0 | 5.0.0 |
| tm_array | 9/9 | 100.0 | 0 | 9 | 0 | 0 | 0 |  | 2/0/0/0/0 | 5.0.0 |
| tm_atomic_mutex | 4/4 | 100.0 | 0 | 4 | 0 | 0 | 0 |  | 0/0/0/2/0 | 5.0.0 |
| tm_chrono | 6/6 | 100.0 | 0 | 6 | 0 | 0 | 0 |  | 4/0/0/0/0 | 5.0.0 |
| tm_complex | 7/7 | 100.0 | 0 | 7 | 0 | 0 | 0 |  | 2/0/0/0/0 | 5.0.0 |
| tm_exception | 17/17 | 100.0 | 0 | 17 | 0 | 0 | 2 |  | 3/1/0/1/0 | 5.0.0 |
| tm_function | 16/16 | 100.0 | 0 | 16 | 0 | 0 | 0 |  | 0/0/0/5/0 | 5.0.0 |
| tm_initializer_list | 13/13 | 100.0 | 0 | 13 | 0 | 0 | 1 |  | 9/0/0/2/0 | 5.0.0 |
| tm_map | 28/28 | 100.0 | 0 | 28 | 0 | 0 | 0 |  | 7/2/0/1/0 | 5.0.0 |
| tm_members | 19/19 | 100.0 | 0 | 19 | 0 | 0 | 2 |  | 11/1/1/6/0 | 5.0.0 |
| tm_optional | 11/11 | 100.0 | 0 | 11 | 0 | 0 | 0 |  | 4/4/4/0/0 | 5.0.0 |
| tm_pair_tuple | 14/14 | 100.0 | 0 | 14 | 0 | 0 | 0 |  | 3/0/0/0/0 | 5.0.0 |
| tm_path | 6/6 | 100.0 | 0 | 6 | 0 | 0 | 0 |  | 2/0/0/1/0 | 5.0.0 |
| tm_sequence | 27/27 | 100.0 | 0 | 27 | 0 | 0 | 0 |  | 7/0/0/0/0 | 5.0.0 |
| tm_shared_ptr | 16/16 | 100.0 | 0 | 16 | 0 | 0 | 0 |  | 4/0/0/3/0 | 5.0.0 |
| tm_span | 6/6 | 100.0 | 0 | 6 | 0 | 0 | 0 |  | 4/0/0/0/0 | 5.0.0 |
| tm_stream | 12/12 | 100.0 | 0 | 12 | 0 | 0 | 2 |  | 1/0/0/4/0 | 5.0.0 |
| tm_string | 12/12 | 100.0 | 0 | 12 | 0 | 0 | 0 |  | 1/0/0/0/0 | 5.0.0 |
| tm_string_view | 8/8 | 100.0 | 0 | 8 | 0 | 0 | 0 |  | 1/0/0/0/0 | 5.0.0 |
| tm_unique_ptr | 17/17 | 100.0 | 0 | 17 | 0 | 0 | 2 |  | 3/0/0/4/0 | 5.0.0 |
| tm_variant | 7/7 | 100.0 | 0 | 7 | 0 | 0 | 0 |  | 2/1/2/1/0 | 5.0.0 |
| tm_vector | 43/43 | 100.0 | 0 | 43 | 0 | 0 | 3 |  | 2/0/0/1/0 | 5.0.0 |
| tm_wide_string | 9/9 | 100.0 | 0 | 9 | 0 | 0 | 0 |  | 0/0/0/0/0 | 5.0.0 |

libraries measured: 23 of 23 rows
surface (unique mangled, net of exclusions, not-exported and earlier-bound): 322
expected drops (several C++ entry points behind one Julia method, by design): 12
callable (surface less expected): 310
bound:   310/310 = 100.0%  (tier 3: 0, tier 2: 310)
traps:   0   dropped: 0   unexported: 0
pure virtuals (no symbol, called through the vtable): 2 bound of 2 in the surface
thunks in a manifest nothing invokes: 0   thunks invoked outside the surface (STL members): 0
types:   fields 72, blobs 10, byte records (unions/bitfields) 8, opaque 31, imported 0, owners (Managed/factory) 13

misses by cause (count, then the first symbols):

expected drops (not misses):
  8  constructor variant (C1/C2: one Julia method per constructor)
        tm_exception  CodedError::CodedError(std::__cxx11::basic_string<char, std::char_traits<char>, std::allo…
        tm_exception  FineError::FineError(std::__cxx11::basic_string<char, std::char_traits<char>, std::alloca…
        tm_initializer_list  Bag::Bag(std::initializer_list<int>)
        tm_members  Job::Job(Part&)
        tm_stream  SKeeper::SKeeper(std::ostream&)
        tm_unique_ptr  UCounted::UCounted(int)
        tm_vector  VTok::VTok(VTok const&)
        tm_vector  VTok::VTok(int)
  3  destructor variant (D0/D1/D2: one Julia method per class)
        tm_stream  SKeeper::~SKeeper()
        tm_unique_ptr  UCounted::~UCounted()
        tm_vector  VTok::~VTok()
  1  rvalue-reference overload beside its lvalue twin (not emitted)
        tm_members  Record::Record(Record&&)

cpp coverage: 310/310 (100.0%), traps 0, dropped 0, expected 12
```
