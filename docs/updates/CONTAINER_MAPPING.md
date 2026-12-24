# Container mapping

2026-12-23. A design, built a step at a time. **Built: steps 1 to 6, lists of initial
values, streams, members and the containers themselves** (all 2026-12-23; what
differs from the text is said in [Lists of initial values](#lists-of-initial-values),
[Streams](#streams), [Members](#members) and [Containers, as built](#containers-as-built)).
**Step 7 is built too**: views at parameters and returns ([Views](#views)), reading a held
container without a copy, and a container that lasts
([Containers read in place](#containers-read-in-place)).

## The aim

Nobody maps a container by hand: not in a recipe, not in a Hub test, not in the engine
one container at a time. The engine already does this for three kinds of type
(`std::vector` of plain data, `std::array`, text): a name only nominates the type, the
build's own compiler says what the type can do, and the build compiles two or three
small functions that move the value. This draft takes that one rule to every other
container, to streams and to members, so that a new container class in a new library
is covered because of what it has, not because someone listed it.

No recipe key is added. No dialect change is needed: everything is the ownership unit
(build), one runtime module and the C++ generator. Every part reaches a package on a
rebuild.

## What the Hub has today

Counted on 2026-12-23 over the 63 packages' metadata (oneDNN left out): positions where
a standard type is a parameter, a return, or a member of a library record.

| Type | Parameters | Returns | Members | Packages | Today |
|:--|--:|--:|--:|--:|:--|
| `std::initializer_list<T>` | 640 | 0 | 0 | 10 | a Julia vector or tuple, since step 1 (nothing built one before) |
| `std::ostream&` | 323 | 34 | 28 | 14 | a Julia `IO` at a parameter, since step 2 (nothing made a stream before) |
| `std::istream&` | 219 | 12 | 13 | 8 | an `IO`, a `String` or bytes at a parameter, since step 2 |
| `std::vector<T>` | 406 | 86 | 564 | 17 | a Julia `Vector` at a parameter or return; a member is bytes |
| `std::string` | 3,274 | 750 | 356 | 22 | text everywhere; a member cannot be assigned |
| `std::map` / `unordered_map` | 51 | 18 | 147 | 9 | bytes; no reader |
| `std::shared_ptr` / `unique_ptr` | 189 | 86 | 399 | 12 | held; `pointee(x)`; a member is bytes |
| `std::atomic<T>` | 14 | 2 | 311 | 8 | a member is bytes |
| `std::pair` / `tuple` | 151 | 95 | 24 | 10 | a struct with `first`, `second` where it has a layout |
| `std::optional<T>` | 2 | 16 | 7 | 5 | bytes |
| `std::set`, `deque`, `list`, `unordered_set` | 15 | 4 | 49 | 8 | bytes |
| `std::span<T>` | 17 | 0 | 2 | 2 | its struct |
| `std::variant` | 0 | 0 | 2 | 1 | bytes |

The order of the work below follows these counts, not the standard's table of contents.

## What a user gets

| C++ | Julia value | Given to C++ | Returned from C++ |
|:--|:--|:--|:--|
| a sequence (`vector`, `deque`, `list`, a library's own) | `Vector{T}` | any vector or iterable of `T` | `Vector{T}` |
| a set (`set`, `unordered_set`) | `Set{T}` | any set or iterable | `Set{T}` |
| a map (`map`, `unordered_map`, a library's own) | `Dict{K,V}` | any `AbstractDict` or iterable of pairs | `Dict{K,V}` |
| a multimap / multiset | `Vector{Pair{K,V}}` / `Vector{T}` | the same | the same, in C++'s order |
| `optional<T>` and its like | `Union{T, Nothing}` | a `T` or `nothing` | a `T` or `nothing` |
| `variant<A, B, …>` | the value of the alternative it holds | a value of any alternative | that value |
| `pair`, `tuple` | `Pair` / `Tuple` inside another container; the struct it is today where it stands alone | a tuple or pair | as today |
| `initializer_list<T>` | — | a vector or tuple of `T` | (never returned) |
| `std::ostream&` | — | any Julia `IO` | — |
| `std::istream&` | — | a Julia `IO`, a `String` or bytes | — |
| `atomic<T>` (a member) | `T` | — | — |

Elements nest: `map<string, vector<int>>` is a `Dict{String, Vector{Int32}}`. An element
that is text is a `String`. An element that is a class the library must end (yaml-cpp's
`Node` in a `vector<Node>`) is a held copy of it, so the vector is a `Vector` of held
objects. An enum element is the wrapper's enum type, not its integer (arrays give the
integer today; that is corrected with this).

What a position took before still passes: a held object, a pointer the library
returned. And every changed return keeps its old form under a second name
(`<name>_held`), as vectors did, so a caller that used the bytes or the object has one
name to change.

## The rule: a container is known by what it has

The name picks which types are worth asking about. Then the ownership unit asks the
compiler, and the compiler's answer (stated in the name of an instantiation, read off
the unit's IR, as for arrays) is the only thing the wrapper acts on.

| Kind | What the compiler must find | Julia |
|:--|:--|:--|
| contiguous | `data()` and `size()` (built today) | `Vector{T}`, copied in one block |
| range | `begin()` and `end()` on a const object, a forward iterator, an element type | `Vector{T}` |
| set | a range with `key_type`, no `mapped_type`, element equal to the key | `Set{T}` |
| map | a range with `key_type` and `mapped_type`, whose element has `first` and `second` | `Dict{K,V}` |
| multi | a set or map whose `insert` returns an iterator and not a pair | a `Vector` |
| optional | `has_value()`, `operator*`, made from nothing and from a value | `Union{T, Nothing}` |
| variant | `index()` and `std::variant_size` | the alternative |
| tuple | `std::tuple_size` and `std::get` | `Tuple` / `Pair` |
| cell | `load()` and `store(v)` | `T` |
| list of initial values | `begin()`, `size()`, no public constructor | built from a vector |
| stream | derives from `std::basic_ostream<char>` or `basic_istream<char>` | a Julia `IO` |

A class that only looks like one of these fails the question and keeps what it has
today. The answers go into the metadata beside the array answers, with the reason for
every refusal, and a wrap line says which types were described and not carried.

## How a value crosses

No layout of a container is ever read in Julia. Each described type gets up to three
functions in the ownership unit:

- **where its elements are.** It writes the addresses of the elements into a buffer
  Julia hands it and returns how many there are. For a map it writes two addresses per
  element (key, value); for an optional none or one; for a variant it also says which
  alternative. Julia then reads each address as what the element is: plain data is
  loaded, text is read by the reader the build recorded, a nested container is asked
  the same question.
- **build one.** Given the addresses of built elements, it constructs the container in
  storage Julia gives it, moving each element in (the range constructor where the type
  has one, else `insert`/`emplace`). The object is then asked its size back, and one
  that does not hold what it was given is ended and refused, as arrays do.
- **assign one.** Move-assigns a built object over an existing one. This is what a
  member write and an out-parameter need.

Ending, copying and moving are the functions every by-value type already has.

Nesting needs no special case: each container type is its own row, and a row's element
names either plain data, text, or another row. The Julia side is one tree per type
(`Shape`), written as a constant in the wrapper, and one runtime module
(`Runtime/CxxContainers.jl`) with a reader and a builder that walk it. A contiguous
level of plain data keeps today's single-block copy; that path does not move.

Cost of a call: one C call per container level to get the addresses, then Julia loads.
A `map<string, int>` of 1,000 entries is one call and 2,000 loads.

## Positions

- **By value, `const&`, `&&`:** built before the call, ended in the `finally`.
- **A reference that is not `const`:** copied in, called, copied back into the caller's
  own `Vector`, `Dict` or `Set`, only when the call returned. The vector rules carry
  over unchanged (a range cannot be written back; one object at two such positions is
  refused before anything is built).
- **Returned by value:** built in the caller's buffer, read, ended.
- **Returned by `const&`:** read where the library keeps it, before anything the call built for
  its arguments ends (it may be one of them). The address stays under `<name>_ptr`.
- **A pointer to one:** unchanged, an address. It may be null or an array.
- **Overloads:** the rules written for vectors and text apply as they are. A position
  is `::Any` unless an overload set disagrees on it; then it is spelled by the Julia
  collection type; and a position takes no Julia collection where a sibling overload
  takes that same Julia type there as something else.

## Containers, as built

`OwnershipContainers.jl`, `CxxContainers.jl`, `ContainersCpp.jl`; `test_containers.jl`,
`test_containers_live.jl`. What the text above leaves open, or says otherwise:

- **What is inside a container is named by the compiler.** A type's own row states what
  its parts are; each part that is a class gets a row named `ctr_part<k, …>` of its
  parent, and the unit is compiled again. No nested type is read off a spelling, so a
  library's own container of containers is described like a standard one.
- **Text needs no row and no layout.** Where a part is a string, the function that says
  where the elements are gives its characters and their count, and the one that builds
  takes the same. A `map<string, int>` is one call either way, plus one to grow the
  buffer past 16 elements.
- **Elements are handed over in columns**, one per part: where the first is and how far
  the next. That is an address per element without a buffer of addresses.
- **A library's own class counts only if it can be built from its elements.** A class
  that is more than they are (a scene with a `begin()`) would lose the rest.
- `std::vector<T>` of a class is not nominated twice: its array row is asked again as a
  container when the compiler says its elements are no plain data.
- A map or a set given two elements C++ holds equal is an error before the call.
- An optional or a variant the function writes takes a `Ref` that can hold any result.
- An optional or tuple of plain data that C++ returns in registers has a `_held` form
  too: the struct it was.
- **Overloads.** `::Any` only where no other function has the name and as many arguments.
  Beside others a container takes its own form alone, and nothing another position took.
- **The standard-library screen misses ref-qualified members.** `_is_stdlib_internal` knows
  `_ZNSt` and `_ZNKSt`, not `_ZNKRSt`, so `std::optional`'s `value()` and `operator*` that a
  library instantiates are bound as its own functions, as they were. The unit asks
  `operator->` first so that it adds none. Closing the screen would take functions away
  from wrappers that have them, and is not done here.
- **Beside a stream**, containers are built first (an input `IO` stays unread when an
  element is refused), and both are written back only when the call returned.
- Not carried: a `std::variant` of plain data by value (its layout is not in the
  metadata, so the call was a refusal and still is), and an element C++ cannot copy.

## Lists of initial values

`std::initializer_list<T>` has no public constructor, so the unit writes its two words
(a pointer and a count, in the order the library's own standard library uses) and then
asks the object: `begin()` must be that pointer and `size()` that count, else the other
order is tried, else the row is refused. The elements are a block Julia builds and
keeps for the call. So `logger("name", [sink1, sink2])` and every constructor written
for `{a, b, c}` takes a Julia vector or tuple.

**Built 2026-12-23** (`OwnershipUnit.LIST_PREAMBLE`, `CxxArrays.list_arg`,
`GeneratorCpp._list_plan`; `test_init_list.jl`, `test_init_list_live.jl`). What the text
above leaves open, or says otherwise:

- The two orders of the words are tried at each call, not once at build: the function
  asks the object it has just made, and a call it cannot make a list for is an error.
  The row is refused at build only when the type is not two words with `begin()` and
  `size()`.
- An element is plain data, a string, a list itself (to any depth: Eigen has 78 such
  positions), or a copy of an object. The build is asked how a class is copied and ended
  because a list holds it, whether or not any function returns or takes one by value;
  the answers are filed apart (`ownership.elements`) and change no other position.
- A `std::pair` or `std::tuple` (what a map's constructor takes) is built from a Julia
  one since step 6. Refused, with the reason: a private member of a class, and an element C++ cannot copy (nlohmann's `json_ref`, toml++'s
  `table_init_pair`: C++ builds those in place from each initializer).
- A list of strings has its strings built and ended by functions the unit compiles for
  the string type, on every host, so nothing depends on what the C++ runtime exports.
- An enum element is its integer or an enumerator.
- Overloads: a list takes no Julia vector beside any `std::vector` overload, not only
  one of the same elements, because a vector is converted there and that call worked. A
  tuple is the way to the list.

## Streams

- **`std::ostream&` given a Julia `IO`:** the wrapper makes a string stream for the
  call, passes it, and after the call returns writes what the library wrote to the
  `IO`. A call that throws writes nothing.
- **`std::istream&` given an `IO`, a `String` or bytes:** the input is read to its end
  and handed over as a string stream for the call.
- **A function that keeps the stream** (spdlog's `ostream_sink`) needs one that lasts:
  each module with a stream position gets `std_ostringstream()` and
  `std_istringstream(text)`, like `std_string(text)`; `String(take!(s))` reads one.

This is buffered, not live: output appears when the call returns, and an input `IO` is
consumed whole before it. A live stream (a C++ stream buffer that calls Julia for every
write) is possible later and is not in this draft. Wide streams are left out.

**Built 2026-12-23** (`OwnershipUnit.STREAM_PREAMBLE`, `CxxStreams`,
`Wrapper/Cpp/StreamsCpp.jl`; `test_streams.jl`, `test_streams_live.jl`). What the text
above leaves open, or says otherwise:

- Only `std::ostream` and `std::istream` themselves, by a reference that is not `const`.
  A class derived from one (`std::ofstream&`) needs an object of that class, and takes no
  `IO`; neither does a pointer (`std::ostream*`), which takes a lasting stream.
- A constructor refuses an `IO` (for an input stream, text and bytes too) and says to pass
  a lasting stream: an object made with a stream nearly always keeps it. Any other
  function that keeps the stream is still given a temporary, and nothing in C++ says so.
- A function that returns the stream it was given returns the caller's `IO`.
- A position was never `::Any`; it is what it took, or an `IO`, or a lasting stream. Text
  and bytes go to an input stream only where no overload beside it takes them, a vector
  or a list of initial values included. An `IO` at `f(std::istream&)` beside
  `f(std::ostream&)` is an ambiguity error.
- `<sstream>` in the unit adds no type and no name to a wrapper but the two makers,
  measured on a library that does not include it.

## Members

A struct value read from C++ keeps a container member as bytes, on purpose: the bytes
go stale. Members are read from the object in place, which is what `member` already
does for text.

- `RepliBuild.member(x, :field)` gives the Julia value of any member whose type is
  described: a `Vector`, a `Dict`, a `String`, a `T` for an `atomic<T>`, a typed
  pointer (or `nothing`) for a smart pointer. So does `x.field` on a held object.
- `RepliBuild.setmember!(x, :field, value)` (new) builds a value of the member's type
  and move-assigns it. This also closes "a string member cannot be assigned".
- A path goes through records held by value, as today: `member(model, :asset, :generator)`.

**Built 2026-12-23** (`Builder/OwnershipMembers.jl`, `Runtime/CxxMembers.jl`,
`Wrapper/Cpp/MembersCpp.jl`; `test_members.jl`, `test_members_live.jl`). What the text
above leaves open, or says otherwise:

- A member's type is one row however many members have it, and a type a function names
  shares that function's row. What only a member asks for is filed apart
  (`ownership.members`), so no call changes because of a member.
- A row only a member has compiles no more than a member needs: an atomic its load and
  store, a string one function that sets it, a smart pointer the one that reads it (so a
  `std::unique_ptr` to a class the headers only declare is read too).
- A container has its own assignment; an array and a string get one compiled beside
  them. A string is set by its own `assign`, with no second string made.
- Plain data is written as its bytes. Which members are not plain, and which are `const` or a
  reference, is read off the debug information: a new fact per member, from a rebuild.
- An object member of a class C++ does not copy as bytes is not assigned whole; its own
  members are, by a longer path.
- An iterator has an `operator->` like a smart pointer. A type that can be stepped
  (`operator++`), or that C++ copies as its bytes, is not taken for one.
- Reading works for a record with no fields in Julia too (packed, with bitfields) and for
  a factory class's object. A bitfield itself has the accessors it had.
- `private` is not asked: the compiler's answer is about the type, not the member.
- A shared pointer to a string (`shared_ptr<const std::string>`) is a `Ptr{Cvoid}`: a string
  has no struct in a wrapper.

## Containers read in place

**Built 2026-12-23** (`Runtime/CxxElements.jl`, `Wrapper/Cpp/MakersCpp.jl`, two functions more on
each container's row; `test_held_elements.jl`, `test_held_elements_live.jl`).

- `RepliBuild.elements(x)` and `elements(x, :member, …)` are a view that copies nothing: an
  `AbstractVector`, `AbstractDict`, `AbstractSet`, or a sequence that is counted and visited.
- **A view keeps no address.** It asks the object where its elements are at every read, so a
  container the library resized is read as it is, or is a `BoundsError`. A view of an inner
  array asks the outer one first. A part of a map's entry is found again by its key, of a
  list's by looking for its address among the elements there now, which walks the list.
- A loop over a container that is no block reads its values in one go at the start: a step runs
  the caller's code, which may take an element away.
- `ctrdata` says how many elements there are and, for a class whose elements lie one after
  another, where: asked of the object each time, by where its first and last elements are.
  `ctrfind` is the type's own `find`. A type with none has no lookup here either.
- A `T&` or `T*` a function returns is typed (`Ptr{_RB_AT_<id>{true}}`; `{false}` for `const`)
  where it was a `Ptr{Cvoid}`, so that `elements` knows what it points at. A container returned by
  a reference that is not `const` is described now too; one returned only by pointer is not.
- **A container that lasts**: `std_vector_int([1, 2, 3])`, `make_Bag(1:3)`, for every container
  a call or a member names and C++ can build. It is an object like one a function returned,
  so every position takes it already.
- Not built: writing a map's value, or inserting, in place; an optional, a variant or a tuple
  that lasts. An overload set told apart by the element type alone is ambiguous for a held
  object, as before. Through a pointer to a class of the library's (`Bag*`) nothing says
  whether it was `const`, as for `setmember!`.

## Views

**Built 2026-12-23** (`Builder/OwnershipViews.jl`, `Runtime/CxxViews.jl`,
`Wrapper/Cpp/ViewsCpp.jl`; `test_element_views.jl`, `test_element_views_live.jl`). A
`std::span<T>`, an abseil `Span<T>` or a library's own view takes a Julia vector and comes
back as one.

- Nominated by the name `span<…>`, or by a record's declarations: a public
  constructor from a pointer, `data()`, `size()`, and a pointer among its members. The
  compiler is asked an array's question, and what it says owns its elements is none.
- No function and no convention of its own: a view is an array's row
  (`ARRAY_VERSION`), and `arrmake` makes one over the vector's memory.
- A vector of exactly the element type is viewed where it is; any other is converted for
  the call, or refused where the library writes through the view.
- Returned by value it is a copy of the elements, with `<name>_struct` for the view.
- Overloads: a view takes a Julia vector as a list of initial values does, and gives way
  to a list and to any other container beside it.
- Not carried: a view by a reference that is not `const`; one returned by reference; a
  `std::span<T, N>` by value (its layout has an empty member, and the call was a refusal); a
  view of elements as a data member. A class the debug information only declares cannot be
  passed by value, as before.
- **A view of characters** (`std::string_view`, a library's own) is text both ways: taken
  since 2026-12-05, returned by value or by `const&` and read as a member since 2026-12-23
  (`test_text_views.jl`, `test_text_views_back_live.jl`). Not carried: one inside a container
  (`std::vector<std::string_view>` is a vector of the view's struct, a part of a map or a pair
  likewise: the container's own functions would have to say that a part is one); one a
  `std::function` or a virtual function hands to a Julia function; writing a member;
  `std::span<const char>`, which is bytes by decision; wide views.

## What it does not do

- It copies. A Julia `Dict` made from a C++ map is a copy, and changing it changes
  nothing in C++ until it is passed back or assigned. `RepliBuild.elements` is the view
  that does not.
- A function that keeps the address of a Julia value it was given keeps a temporary, and
  nothing says so: it needs a container that lasts, from the module's maker.
- `std::stack`, `queue`, `priority_queue` have no way to walk them and stay bytes.
- `std::function` stored into a member, `std::any`, `std::expected`: not covered.
- `std::map` order is lost in a `Dict`. Where the order is the point, the held form
  keeps it.
- The old `create_std_*` factories and `CppVector` / `CppMap` stay as they are and are
  not extended.

## Order of building

Each step is one pull request with its own fixture, type-matrix family and tests, and
is useful without the ones after it.

| Step | What | Positions in the Hub | Broken checks it should turn |
|:--|:--|--:|:--|
| 1 (built) | Lists of initial values | 640 | spdlog's sink-list constructors |
| 2 (built) | Streams (buffered, plus the two makers) | 629 | tinygltf, tomlplusplus, spdlog, yaml-cpp stream checks |
| 3 (built) | Members: read any described member, `setmember!` | 564 vector, 356 string, 399 smart pointer, 311 atomic | tinygltf's vector and string members, tomlplusplus's `source_region::path` |
| 4 (built) | Ranges that are not contiguous, sets, class elements | 68, plus `vector` of classes | yaml-cpp's `vector<Node>`, reactphysics3d's `Array` if it has `begin`/`end` |
| 5 (built) | Maps | 216 | re2's named groups, tinygltf's attributes and `ExtensionMap` |
| 6 (built) | `optional`, `variant`, tuples inside containers | 25 + 2 | tomlplusplus's optional value |
| 7 (built) | Views (`span`, a library's own); reading held containers without a copy, and makers | 19 | abseil's `Span<char>` |

Steps 1 and 2 are first because they are the largest counts and the smallest
mechanisms, and neither depends on the tree. Step 3 comes before maps because it needs
only the readers that exist. Steps 4 to 6 are the tree itself, built once in step 4.

## What it costs

- **Build time.** More rows in the ownership unit, so a longer compile of it and no
  extra relink. To be measured on Jolt and llama.cpp at step 3, where the row count
  jumps (members), before it merges.
- **Stream support includes `<sstream>` in the unit**, only in a unit that has a stream
  row. A header's types can reach a library's debug information and from there a
  wrapper; `<memory>` did that once. To be checked on a package with no stream
  position: its wrapper must not move.
- **Callers change on a rebuild.** A function that returned bytes returns a Julia value
  after it. The old form stays under `<name>_held`, but code that read the bytes has to
  change, as ObjectSim did for Jolt's `Create`. The wrap report will list every
  function whose return type changed.

## Decisions taken here, and where a different answer changes the work

1. **Copies both ways, like vectors.** Simplest to reason about and matches what is
   built. No-copy reading of a held container is step 7.
2. **`std::map` is a `Dict`.** The alternative is a `Vector` of pairs in C++'s order
   for every map. `Dict` is what a Julia user reaches for, and the held form keeps the
   order.
3. **Streams are buffered.** The alternative, a live stream calling into Julia on every
   write, is more code in the unit and one more place where C++ calls Julia; it can be
   added behind the same positions later.
4. **One new user-facing name: `RepliBuild.setmember!`.**
5. **An enum element is the wrapper's enum**, in arrays too. That changes the element
   type of vectors of enums that return integers today.
