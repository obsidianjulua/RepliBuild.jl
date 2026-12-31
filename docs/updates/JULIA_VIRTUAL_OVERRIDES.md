# A C++ class's virtual functions implemented in Julia (2026-12-23)

A library that calls back through an object (a listener, a sink, an allocator,
a runnable) declares a class and calls its virtual functions. In C++ the user
derives from it. This is the Julia side of that.

## What a user writes

```julia
l = ManagedEventListener(onContact = data -> handle(data))   # functions by their C++ names
setEventListener(world, l)                                    # passes as EventListener* or EventListener&

r = ManagedRunnable() do                                      # the one pure virtual function
    work()
end
j = ManagedJob("nightly", 3; doStep = i -> i * i)             # constructor arguments first

RepliBuild.release!(l)                                        # delete it now
own(sink_list, RepliBuild.disown!(s))                         # the library deletes it from here on

logger = Managedlogger("jl", Managedsink(sink_it_ = f))       # taken as a std::shared_ptr<sink>: given to it
p = RepliBuild.shared(Managedsink(sink_it_ = f))              # a std::shared_ptr Julia holds, for more than one use
l = ManagedListener(onText = s -> Listener_onText_base(l, s) * "!")   # the class's own version, and more
```

Nothing is written in the recipe. A name several C++ overloads share is one
Julia function, and it implements each overload it has a method for.

## Who does what

- **The build** (`Builder/OverrideUnit.jl`, step 4b) writes `replibuild_over.cpp`:
  per class a subclass `dir_<n>` whose overrides call a C function pointer held
  in the object, or the class's own version where there is none;
  `replibuild_over::m<id>(slots, context, args...)` per constructor call; and
  `replibuild_over_end_<n>`. The library's compiler lays out the object and its
  vtable: neither Julia nor the generator knows either. The unit is relinked
  together with the forced unit, so it costs one compile and no extra link. A
  library that does not link with it is linked without it.
- **The compiler answers** which classes and functions: one line per function,
  compiled or dropped with its message. What a call carries is stated in an
  instantiation's name (`over_facts`), as for a `std::function`, whose
  convention and C++ helpers (`OwnershipUnit.FN_PREAMBLE`) are used as they are.
- **The wrapper** (`Wrapper/Cpp/VirtualOverrides.jl`) has one plain C function per
  signature, one description per class, and a `Managed<X>` with one more field.
- **The runtime** (`Runtime/CxxOverrides.jl`) checks the functions given, makes
  the object, and is what the C functions call.

## Lifetime

The object is Julia's to delete, as any `Managed` object is: keep it for as
long as the library may use it. The Julia functions live as long as the C++
object, whoever deletes it. The subclass's destructor counts a word up and runs
no Julia code; `CxxFunctions`' sweep reads the word when Julia collects. The
word is Julia memory, so the owning type can ask it too: an object the library
has deleted is not deleted again, and using it is an `ArgumentError`.

An object is deleted through its subclass, never through the class's own
deleting destructor, which is called by symbol and would skip the subclass. So
a class whose destructor is not virtual, or is protected, works.

## Smart pointers

For every `std::shared_ptr<B>` and `std::unique_ptr<B>` a function, member or
constructor of the library takes, and every class `X` that is `B` or derives
from it, the unit compiles `replibuild_over_smart_<n>_<q>(dst, X*)`. It builds the
smart pointer from the object as the `X` it is, so a `std::shared_ptr` gets the
subclass's own delete as its deleter (and `enable_shared_from_this` works). A
`std::unique_ptr` deletes through `B*`: the row is refused where `B`'s destructor
is not virtual, and one with a deleter of its own is not made. The smart pointer
is held as any other is (`CxxObjects.Owned`, of the ownership unit's kind for
the type, which the build now also describes where the library takes one by
reference only). Giving the object spends its `Managed` value; the last owner's
destructor releases the Julia functions, by the same word as any deletion.

Not made: a container of smart pointers (`std::vector<std::shared_ptr<B>>`, a list
of initial values) from Julia.

**A virtual function that returns a smart pointer** (spdlog's
`custom_flag_formatter::clone()`, which returns a `std::unique_ptr` to a new
formatter) is still refused, and a pure one refuses its class. It would take: the
function's return type from its declaration (the symbol does not carry it), so
that the maker for that type is compiled before the class is judged; a third
way for a result to come back, beside a value and text, in which the C function
is given the address of an empty smart pointer and Julia has the maker build one
there from the `Managed` object the function returned; and the class kept when
that is its only obstacle. About forty lines across the unit, the runtime and the
generator, none of them in the dialect.

## The class's own version

`<Class>_<f>_base` calls `Class::f` on the object, not through its vtable. The
subclass has that call as `rb_base_<k>`, public there also for a protected
function, and the wrapper's function is compiled and described like any other of
the library's, so its arguments are converted the same way. It is not exported.
A library function of that name keeps the name, and there is then no such call.

## Errors

As for a `std::function`: a Julia error never unwinds through C++. It becomes a
C++ exception that comes back as the Julia error, or, in a `noexcept` virtual
function, inside a `noexcept` function that was given the object, or on a thread
Julia did not start, it is kept and C++ gets a zero. A `std::function`'s kept
error is thrown by the call that passed the function; a virtual function is
called long after its object was passed, so here the thunk call that is running
throws it (`JITManager.keep_for_call`), and with none running it is printed.
Until it is thrown the object's functions are not called again.

A pure virtual function that was not given is an error like any other, with the
function's name in it. It takes the same two ways out.

## Threads

The library may call from its own threads, during a Julia call or after it.
While any such object exists every thunk call is collection-safe
(`JITManager.SAFE_CALLS`).

## What is refused, and why

A class: `final`; a private destructor, or no constructor a subclass can call; a
pure virtual function that is private, or whose call takes or returns a class by
value (other than a `std::string`), a `long double` or a 128-bit integer; one
that needs a symbol nothing defines; one whose name several types share. A class
only a source file declares is passed over without a word.

A function that is not pure, for the same reasons or because it is `final`: it
keeps the class's own version, and the wrap and the docstring say so.

Not seen at all: a class the debug information only declares. With plain `-g`
clang describes a class with virtual functions only where its vtable is
emitted, so an interface written wholly in a header needs `-fstandalone-debug`.

## Limits

- A Julia function that throws, called from inside a `noexcept` function that was
  not itself given the object, ends the process, as in C++. That includes a
  `noexcept` method of the object that calls its own virtual functions.
- When several Julia tasks are inside library calls, an error kept on a library
  thread is thrown by the first of them to return.
- A pointer or reference returned to C++ is not kept alive by Julia. The exception is a Julia string returned as a
  `const char*`, kept per function until the object is destroyed (`CxxFunctions.Texts`).

## Cost

Per call from C++: one indirect call, one Julia dynamic dispatch, and what the
Julia function does: about 120 ns for a function of one integer (one machine,
Julia 1.13). While such an object exists every thunk call is also counted and
collection-safe: 49 ns for a call that takes 37 ns otherwise. Per class in the build: one subclass (reactphysics3d: 39 classes, 0.2 MB of a 7.1 MB library
with full debug information).
