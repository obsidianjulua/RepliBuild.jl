"""
    RepliBuild.StdStrings

A `std::basic_string<char>` returned by value, read into a Julia `String`
(2026-11-13).

A C++ function returning `std::string` crosses Tier 2 through a hidden return
pointer, and C++ builds the object there. The object is not trivially
relocatable: libstdc++'s `_M_p` points into the object itself when the string
is short. So it is read, and ended, where the callee built it. That is the
caller's buffer (`FunctionGen.returns_in_caller_buffer`): the wrapper allocates
it (`JITManager.return_slot`), the thunk forwards it as the hidden pointer, and
`take_string!` reads the characters there, calls the destructor on it, and
returns the `String`. The bytes copied into the `String` are all that outlives
the call.

What the slot's bytes mean is the record's own DWARF, recorded by the build
(`record_abi`'s `string_layout`, `Compiler._string_layout`): never a
hardcoded 32 or 24. `string_reader` recognises the two layouts that exist and
refuses anything else, and the generator then keeps the opaque stand-in with
the reason in the wrapper.

The destructor is found per host at first use (`destructor`): through the
wrapped library's own handle, which on ELF also searches the libraries it
depends on (libstdc++ defines `basic_string<char>`'s members when the library
does not), and on PE, where a handle sees only its own DLL, the C++ runtime
by name. A destructor that cannot be found keeps the stand-in and says so once:
a string is never left unended silently.

The same constructor and destructor make a `StdString` (2026-12-12): a
`std::string` from Julia text that lasts as long as Julia holds it, for a
function that keeps a reference to the string it is given (`kept_string`).
"""
module StdStrings

import Libdl
import ..host_record_abi

"""
    Reader

How to read a string out of its slot.

- `:pointer_length` (libstdc++): the characters are at the pointer stored at
  `ptr`, and there are as many as the `size_t` at `len` says. The pointer may
  point into the slot (a short string) or to the heap; the slot never moved, so
  either is right.
- `:short_long` (libc++): the bit at `flag_bit` says which arm of the union is
  live. Long: pointer at `ptr`, length at `len`. Short: the characters are in
  the slot at `short_data`, and the length is the `short_len_bits`-bit field at
  `short_len_bit`.

Bit positions are absolute, from the start of the slot, little-endian.
"""
struct Reader
    kind::Symbol
    ptr::Int
    len::Int
    flag_bit::Int
    short_data::Int
    short_len_bit::Int
    short_len_bits::Int
end
Reader(kind::Symbol, ptr::Int, len::Int) = Reader(kind, ptr, len, -1, -1, -1, 0)

_last(path) = (i = findlast('.', path); i === nothing ? path : path[i+1:end])
_ends(path, suffix) = path == suffix || endswith(path, "." * suffix)
# A path without the build's names for nameless members (`_anon1`, and the
# same with a `_` after it where the record has a member of that name): C++
# reaches the members of an anonymous struct or union as the enclosing
# record's own, so `__s._anon1.__is_long_` is `__s.__is_long_`.
_named(path) = join((c for c in split(String(path), '.') if !occursin(r"^_anon\d+_*$", c)), '.')
_is_pointer(ct) = endswith(strip(String(ct)), "*")
function _is_alloc_hider(ct)
    t = strip(replace(String(ct), r"^(?:(?:const|volatile)\s+)+" => ""))
    return t == "_Alloc_hider" || endswith(t, "::_Alloc_hider")
end

"""
    string_reader(layout) -> Union{Reader,String}

The `Reader` for a recorded `string_layout`, or the reason none can be made (a
`String`, which the generator writes into the wrapper beside the stand-in).

Only `char` strings: a `wchar_t`, `char16_t` or `char32_t` string needs a
transcoding the caller must choose. Recognised by the leaves' own names, at any
nesting (the paths keep it: libc++'s `__rep_` sits inside a compressed pair in
older releases, as a member in newer ones):

- libstdc++: a pointer leaf named `_M_p` and a leaf named `_M_string_length`.
- libc++: the `__l` arm's `__data_` (a pointer) and `__size_`, the `__s` arm's
  `__data_` (an array) and its `__size_` and `__is_long_` bitfields, whether
  the bitfields are `__s`'s own members or sit in an anonymous struct inside
  it (LLVM 23). A libc++
  without the `__is_long_` bit (before LLVM 19 the flag was folded into the
  capacity or the size, differently per layout) is refused, not guessed.
"""
function string_reader(layout::AbstractDict)::Union{Reader,String}
    u = get(layout, "unread", nothing)
    u === nothing || return "its layout could not be read from the DWARF: $(u)"
    ct = get(layout, "char_type", nothing)
    ct == "char" || return "its character type is `$(something(ct, "unknown"))`; only `char` strings are decoded"
    leaves = get(layout, "leaves", Any[])
    isempty(leaves) && return "its layout has no members"
    find(pred) = (i = findfirst(pred, leaves); i === nothing ? nothing : leaves[i])
    path(l) = String(get(l, "path", ""))
    byte(l) = get(l, "offset", nothing)

    p = find(l -> _last(path(l)) == "_M_p" && _is_pointer(get(l, "c_type", "")) && byte(l) !== nothing)
    n = find(l -> _last(path(l)) == "_M_string_length" && byte(l) !== nothing)
    if p !== nothing && n !== nothing
        return Reader(:pointer_length, Int(byte(p)), Int(byte(n)))
    end
    # libstdc++ homes `_Alloc_hider` behind its constructors: where the unit
    # emits no basic_string constructor (Ubuntu 24.04's libstdc++ 13 at
    # -std=c++17; libstdc++ 16 emits one), clang writes a declaration-only DIE
    # and the build's walk leaves `_M_dataplus` a leaf (it descends only into a
    # record with members). `_Alloc_hider`'s one data member is the pointer
    # `_M_p`, so a leaf of that name and type spanning exactly a pointer is that
    # pointer at the leaf's offset. A declaration carries no byte_size, so the
    # member's recorded size is 0; its span is then the distance to the next
    # leaf the DWARF places after it. Any other span is refused: it would mean
    # a libstdc++ whose `_Alloc_hider` holds more than the pointer.
    if p === nothing && n !== nothing
        dp = find(l -> _last(path(l)) == "_M_dataplus" && _is_alloc_hider(get(l, "c_type", "")) &&
                       byte(l) !== nothing)
        if dp !== nothing
            at = Int(byte(dp))
            sz = Int(get(dp, "size", 0))
            if sz == 0
                later = [Int(byte(l)) for l in leaves if byte(l) !== nothing && Int(byte(l)) > at]
                sz = isempty(later) ? 0 : minimum(later) - at
            end
            sz == sizeof(Ptr{Cvoid}) && return Reader(:pointer_length, at, Int(byte(n)))
            return "its `_Alloc_hider` has no definition in the DWARF and spans $(sz) bytes, not a pointer; that layout is not decoded"
        end
    end

    # Where libc++ keeps the two bitfields moved between releases: directly in
    # `__short` (LLVM 19), or in an anonymous struct inside it (LLVM 23, read
    # off MSYS2 CLANG64's libc++: `__s._anon1.__is_long_`). Both are the same
    # members to C++, so the nameless levels are taken out before matching.
    named(l) = _named(path(l))
    ld = find(l -> _ends(named(l), "__l.__data_") && _is_pointer(get(l, "c_type", "")) && byte(l) !== nothing)
    ln = find(l -> _ends(named(l), "__l.__size_") && byte(l) !== nothing)
    sd = find(l -> _ends(named(l), "__s.__data_") && byte(l) !== nothing)
    sn = find(l -> _ends(named(l), "__s.__size_") && haskey(l, "data_bit_offset"))
    sf = find(l -> _ends(named(l), "__s.__is_long_") && haskey(l, "data_bit_offset") &&
                   Int(get(l, "bit_size", 0)) == 1)
    if ld !== nothing && ln !== nothing && sd !== nothing && sn !== nothing && sf !== nothing
        return Reader(:short_long, Int(byte(ld)), Int(byte(ln)), Int(sf["data_bit_offset"]),
                      Int(byte(sd)), Int(sn["data_bit_offset"]), Int(sn["bit_size"]))
    end
    if ld !== nothing || sd !== nothing
        return "it is a libc++ string without the `__is_long_` bit; that layout is not decoded"
    end
    return "its layout is neither libstdc++'s (`_M_p`, `_M_string_length`) nor libc++'s (`__l`, `__s`)"
end

# `nbits` bits at absolute bit `bit` of the bytes at `p`, little-endian.
function _bits(p::Ptr{UInt8}, bit::Int, nbits::Int)
    v = UInt64(0)
    first, last = bit ÷ 8, (bit + nbits - 1) ÷ 8
    for i in last:-1:first
        v = (v << 8) | unsafe_load(p + i)
    end
    return (v >> (bit - 8first)) & ((UInt64(1) << nbits) - 1)
end

"""
    read_string(p, reader) -> String

Copy the characters of the string object at `p` into a `String`. The caller
keeps the object where it is and ends it after this (`take_string!`).
"""
function read_string(p::Ptr, r::Reader)::String
    (d, n) = _characters(p, r)
    return unsafe_string(d, n)
end

# Where the characters of the string object at `p` are, and how many: read
# from the object each time, since C++ may have changed it.
function _characters(p::Ptr, r::Reader)::Tuple{Ptr{UInt8},Int}
    q = Ptr{UInt8}(p)
    if r.kind === :pointer_length
        return (unsafe_load(Ptr{Ptr{UInt8}}(q + r.ptr)), Int(unsafe_load(Ptr{Csize_t}(q + r.len))))
    elseif r.kind === :short_long
        if _bits(q, r.flag_bit, 1) == 1
            return (unsafe_load(Ptr{Ptr{UInt8}}(q + r.ptr)), Int(unsafe_load(Ptr{Csize_t}(q + r.len))))
        end
        return (q + r.short_data, Int(_bits(q, r.short_len_bit, r.short_len_bits)))
    end
    throw(ArgumentError("StdStrings.read_string: unknown reader kind $(r.kind)"))
end

"""
    cxx_runtime_libraries(abi) -> Vector{String}

The C++ runtimes a destructor may live in when the wrapped library's own
handle does not reach it, for the host convention `abi`. None on ELF
(`:sysv`, `:aapcs64`): `dlsym` through a library's handle searches the
libraries it depends on. On PE (`:win64`) a handle sees only its own DLL, so
the runtimes MSYS2 CLANG64 and MinGW ship, by name.
"""
cxx_runtime_libraries(abi::Symbol) =
    abi === :win64 ? ["libc++.dll", "libstdc++-6.dll"] : String[]

const _DTORS = Dict{Tuple{String,String},Ptr{Cvoid}}()
const _DTORS_LOCK = ReentrantLock()
const _WARNED = Set{String}()

"""
    destructor(lib, sym; abi = host_record_abi()) -> Ptr{Cvoid}

The address of the destructor `sym` (a complete-object `D1`), found through
`lib`'s own handle, else in `cxx_runtime_libraries(abi)`; `C_NULL` when none
has it. Cached per `(lib, sym)`, so the lookup runs once per host and process.
The constructor a parameter is built with (`string_arg`) is found the same way.
"""
function destructor(lib::AbstractString, sym::AbstractString; abi::Symbol = host_record_abi())::Ptr{Cvoid}
    lock(_DTORS_LOCK) do
        get!(_DTORS, (String(lib), String(sym))) do
            for l in vcat(String(lib), cxx_runtime_libraries(abi))
                h = Libdl.dlopen(l; throw_error = false)
                h === nothing && continue
                p = Libdl.dlsym(h, sym; throw_error = false)
                p === nothing || return p
            end
            C_NULL
        end
    end
end

"""
    take_string!(slot, reader, lib, sym, fname) -> Union{String, bytes}

The end of a wrapper call returning `std::string`: the C++ object is in
`slot` (`JITManager.return_slot`), where the callee built it. Read it into a
`String`, then call its destructor `sym` on it, even when the read throws. When
this host has no such destructor (`destructor` is `C_NULL`), the slot's bytes
are returned as they always were, and a warning names the function once: what
the string owns on the heap is not freed.
"""
function take_string!(slot, r::Reader, lib::AbstractString, sym::AbstractString, fname::AbstractString)
    d = destructor(lib, sym)
    GC.@preserve slot begin
        p = Ptr{Cvoid}(_slot_address(slot))
        if d == C_NULL
            lock(_DTORS_LOCK) do
                fname in _WARNED || (push!(_WARNED, String(fname));
                    @warn "$fname: std::string returned as its raw bytes, because this host has no " *
                          "`$sym` in $lib or the C++ runtime; what the string owns on the heap is not freed.")
            end
            return slot isa Base.RefValue ? slot[] : slot
        end
        try
            return read_string(p, r)
        finally
            ccall(d, Cvoid, (Ptr{Cvoid},), p)
        end
    end
end
_slot_address(slot::Base.RefValue) = Base.unsafe_convert(Ptr{Cvoid}, slot)
_slot_address(slot) = pointer_from_objref(slot)

# ── Parameters: a Julia String where C++ takes std::string (2026-11-15) ──────

"""
    StringArg

A `std::string` object a wrapper passes where C++ takes one by `const&` or by
value: either built by `string_arg` from a Julia string into `slot` (the
record's bytes, owned here and ended by `release!`), or an existing object the
caller passed (`slot === nothing`: passed through, never ended; `keep` is the
Julia object that owns it, a `CppString`, held alive across the call).
"""
struct StringArg
    slot::Union{Nothing,Vector{UInt8}}
    ptr::Ptr{Cvoid}
    dtor::Ptr{Cvoid}
    keep::Any
end

"The address the thunk or ccall receives: the std::string object."
address(a::StringArg) = a.ptr

"Releases (`release!`) counted, for tests: a throw through the call must end the slot too."
const RELEASES = Ref(0)

"""
    string_arg(x, bytes, lib, ctor, takes_allocator, dtor, fname) -> StringArg

The object a wrapper passes for a `std::string` parameter. A pointer passes
through: it is an existing object the caller owns. So does anything that
converts to one (`Base.unsafe_convert(Ptr{Cvoid}, x)`: the STL wrapper's
`CppString`), kept alive in the `StringArg`. A Julia string is built
into a fresh slot of `bytes` bytes with the constructor `ctor` (the
complete-object `C1` of `basic_string(const char*, size_type[, const
allocator&])`, found per host at first use through `lib`'s handle like the
destructor), under `GC.@preserve` of the string; `takes_allocator` passes a
byte as the empty allocator. `dtor` ends it in `release!`. With no
constructor or destructor on this host the string cannot be passed at all:
an error naming the function and the symbol, never a silent byte stand-in.
"""
string_arg(x::Ptr, bytes::Int, lib, ctor, takes_allocator::Bool, dtor, fname) =
    StringArg(nothing, Ptr{Cvoid}(x), C_NULL, nothing)
string_arg(x, bytes::Int, lib, ctor, takes_allocator::Bool, dtor, fname) =
    StringArg(nothing, Base.unsafe_convert(Ptr{Cvoid}, x), C_NULL, x)
function string_arg(x::AbstractString, bytes::Int, lib::AbstractString, ctor::AbstractString,
                    takes_allocator::Bool, dtor::AbstractString, fname::AbstractString)
    c = destructor(lib, ctor)
    d = destructor(lib, dtor)
    if c == C_NULL || d == C_NULL
        sym = c == C_NULL ? ctor : dtor
        error("$fname: cannot pass a Julia string where C++ takes std::string, because this host " *
              "has no `$sym` in $lib or the C++ runtime. Pass a pointer to an existing " *
              "std::string object instead.")
    end
    s = String(x)
    slot = Vector{UInt8}(undef, max(bytes, 1))
    alloc = Ref{UInt8}(0x00)                   # an empty class: one byte nobody reads
    GC.@preserve s slot alloc begin
        if takes_allocator
            ccall(c, Cvoid, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{Cvoid}),
                  pointer(slot), pointer(s), sizeof(s), Base.unsafe_convert(Ptr{UInt8}, alloc))
        else
            ccall(c, Cvoid, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t), pointer(slot), pointer(s), sizeof(s))
        end
    end
    return StringArg(slot, pointer(slot), d, nothing)
end

"""
    Builder(symbol)

A function the build compiled into the wrapped library that constructs a
`std::string` from characters, for a host whose C++ runtime exports no
constructor to call (`Compiler._mark_string_constructors!`): libc++ keeps
`basic_string(const char*, size_type)` out of its ABI, as an inline member every
binary compiles for itself, so `libc++.dll` has none. Its C signature is
`int symbol(void* slot, const char* p, size_t n)` (`OwnershipUnit`,
`replibuild_own_string_<n>`): a placement new of the type from `(p, n)`, the
overload the build's compiler picked; 0 when the object was built, 1 when the
constructor threw, 2 when the type has no constructor from a pointer and a
length. Nothing was built when it is not 0.
"""
struct Builder
    symbol::String
end

"""
    string_arg(x, bytes, lib, builder::Builder, dtor, fname) -> StringArg

`string_arg` where the object is built by `builder`, the function the build
compiled into `lib`, found per host at first use through `lib`'s handle. A
pointer and a `CppString` pass through as with a constructor. The object is
ended by the complete-object destructor `dtor`, found like the constructor's
(`destructor`), in `release!`. With no builder in `lib` (a wrapper and a
library from different builds) or no destructor on this host the string is not
passed: an error naming the function and the symbol.
"""
string_arg(x::Ptr, bytes::Int, lib, builder::Builder, dtor, fname) =
    StringArg(nothing, Ptr{Cvoid}(x), C_NULL, nothing)
string_arg(x, bytes::Int, lib, builder::Builder, dtor, fname) =
    StringArg(nothing, Base.unsafe_convert(Ptr{Cvoid}, x), C_NULL, x)
function string_arg(x::AbstractString, bytes::Int, lib::AbstractString, builder::Builder,
                    dtor::AbstractString, fname::AbstractString)
    c = destructor(lib, builder.symbol)
    c == C_NULL &&
        error("$fname: `$lib` has no `$(builder.symbol)`, the function its wrapper builds a std::string " *
              "with. The wrapper and the library are not from the same build: run RepliBuild.build and " *
              "RepliBuild.wrap again.")
    d = destructor(lib, dtor)
    d == C_NULL &&
        error("$fname: cannot pass a Julia string where C++ takes std::string, because this host " *
              "has no `$dtor` in $lib or the C++ runtime. Pass a pointer to an existing " *
              "std::string object instead.")
    return build_string(x, bytes, c, d, fname)
end

"""
    build_string(x, bytes, builder, dtor, fname) -> StringArg

The object for the Julia string `x`, built in a fresh slot of `bytes` bytes by
the function at `builder` (`Builder`'s C signature), under `GC.@preserve` of the
string; ended by the destructor at `dtor` in `release!`. A nonzero status (the
C++ constructor threw, or the type has no constructor from a pointer and a
length) built nothing, so nothing is ended: an error naming `fname` and why.
"""
function build_string(x::AbstractString, bytes::Int, builder::Ptr{Cvoid}, dtor::Ptr{Cvoid}, fname::AbstractString)
    s = String(x)
    slot = Vector{UInt8}(undef, max(bytes, 1))
    status = GC.@preserve s slot ccall(builder, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t),
                                       pointer(slot), pointer(s), sizeof(s))
    status == 0 && return StringArg(slot, pointer(slot), dtor, nothing)
    status == 2 &&
        error("$fname: cannot pass a Julia string where C++ takes this std::string: the type has no " *
              "constructor from a pointer and a length. Pass a pointer to an existing std::string object instead.")
    error("$fname: the C++ std::string constructor threw while building the argument from a Julia " *
          "string of $(sizeof(s)) bytes; nothing was built and the function was not called.")
end

"""
    release!(a::StringArg)

End the object `string_arg` built (its destructor on the slot); nothing for a
pointer that passed through. Called in a `finally`, so a throw through the
call ends it too.
"""
function release!(a::StringArg)
    a.slot === nothing && return nothing
    GC.@preserve a ccall(a.dtor, Cvoid, (Ptr{Cvoid},), a.ptr)
    RELEASES[] += 1
    return nothing
end

# ── A std::string that lasts (2026-12-12) ────────────────────────────────────

"""
    Maker(ptr, takes_allocator, builder)

What constructs a `std::string` from characters at an address: the type's own
constructor, given a stand-in for its empty allocator or not, or a function the
build compiled (`Builder`).
"""
struct Maker
    ptr::Ptr{Cvoid}
    takes_allocator::Bool
    builder::Bool
end

# The object made at `p` from the text of `s`; false when a builder made none.
function _construct!(m::Maker, p::Ptr{Cvoid}, s::String)::Bool
    alloc = Ref{UInt8}(0x00)                   # an empty class: one byte nobody reads
    GC.@preserve s alloc begin
        m.builder && return ccall(m.ptr, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t), p, pointer(s), sizeof(s)) == 0
        m.takes_allocator ?
            ccall(m.ptr, Cvoid, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{Cvoid}), p, pointer(s), sizeof(s),
                  Base.unsafe_convert(Ptr{UInt8}, alloc)) :
            ccall(m.ptr, Cvoid, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t), p, pointer(s), sizeof(s))
    end
    return true
end

"""
    StdString <: AbstractString

A `std::basic_string<char, …>` made from Julia text that lasts as long as
Julia holds it: built by the same constructor a parameter's temporary is
(`string_arg`), in storage of its own that never moves, and ended once, by its
destructor, when Julia collects it or at `RepliBuild.release!(s)`.

It is what a caller passes where a function keeps a reference to the string it
is given (`kept_string`): the function is given this object, never a copy, so
what it keeps points at characters that live as long as `s`. It passes at
`const std::string&` and at `std::string&` (the function may change it, and
`s` reads what it wrote) as the object itself. By value it is copied, as C++
copies a named string (`by_value`): the function gets a temporary, and `s` is
left as it was whatever the function does with its parameter. It is an `AbstractString` whose characters are read from the C++ object each
time: `String(s)` copies them out.

`s[] = text` replaces its text, `append!(s, text)` adds to it, and `s[]` is the
text as a `String`.

Made by the `std_string` function of a generated module (`lasting`), which
knows the type's constructor, destructor and layout. The same function given an
address (`existing`) names a string that is C++'s own: read and written like
any other, and never ended by Julia.
"""
mutable struct StdString <: AbstractString
    const slot::Vector{UInt8}
    ptr::Ptr{Cvoid}             # the object; C_NULL once ended
    const dtor::Ptr{Cvoid}
    const reader::Reader
    const maker::Maker
    const owned::Bool           # false for an object of C++'s (`existing`): never ended here
    StdString(slot, ptr, dtor, reader, maker = Maker(C_NULL, false, false), owned = true) =
        new(slot, ptr, dtor, reader, maker, owned)
end

"Lasting strings ended (by `release!` or the collector), for tests: each is ended once."
const LASTING_ENDED = Threads.Atomic{Int}(0)

# The finalizer, and `release!`: one check and one C call, never a throw or a
# task switch.
function _end_lasting!(s::StdString)
    p = s.ptr
    p == C_NULL && return nothing
    s.ptr = C_NULL
    s.owned || return nothing
    ccall(s.dtor, Cvoid, (Ptr{Cvoid},), p)
    Threads.atomic_add!(LASTING_ENDED, 1)
    return nothing
end

function _lasting(a::StringArg, r::Reader, m::Maker)
    s = StdString(a.slot, a.ptr, a.dtor, r, m)
    return finalizer(_end_lasting!, s)
end

"""
    lasting(text, bytes, lib, ctor, takes_allocator, dtor, reader) -> StdString
    lasting(text, bytes, lib, builder::Builder, dtor, reader) -> StdString

A `StdString` holding a copy of `text`, built as `string_arg` builds a
parameter's temporary (the constructor `ctor` found through `lib`, or the
function `builder` the build compiled into it) and ended by `dtor`; `reader`
is how its characters are read. What a generated module's `std_string` calls.
"""
lasting(text::AbstractString, bytes::Int, lib::AbstractString, ctor::AbstractString,
        takes_allocator::Bool, dtor::AbstractString, r::Reader) =
    _lasting(string_arg(String(text), bytes, lib, ctor, takes_allocator, dtor, "std_string"), r,
             Maker(destructor(lib, ctor), takes_allocator, false))
lasting(text::AbstractString, bytes::Int, lib::AbstractString, builder::Builder,
        dtor::AbstractString, r::Reader) =
    _lasting(string_arg(String(text), bytes, lib, builder, dtor, "std_string"), r,
             Maker(destructor(lib, builder.symbol), false, true))

"""
    existing(p, lib, ctor, takes_allocator, dtor, reader) -> StdString
    existing(p, lib, builder::Builder, dtor, reader) -> StdString

The `std::string` at `p`, which is C++'s: a string a Julia function was given to
fill. Nothing is copied, and Julia never ends the object, so what this answers is
good for as long as C++ has the string there; for one a function was given, until
the function returns. What a generated module's `std_string` calls for an address.
"""
existing(p::Ptr{Cvoid}, lib::AbstractString, ctor::AbstractString, takes_allocator::Bool,
         dtor::AbstractString, r::Reader) =
    _existing(p, lib, Maker(destructor(lib, ctor), takes_allocator, false), dtor, r)
existing(p::Ptr{Cvoid}, lib::AbstractString, builder::Builder, dtor::AbstractString, r::Reader) =
    _existing(p, lib, Maker(destructor(lib, builder.symbol), false, true), dtor, r)
function _existing(p::Ptr{Cvoid}, lib, m::Maker, dtor, r::Reader)
    p == C_NULL && throw(ArgumentError("std_string: a null pointer is no std::string"))
    return StdString(UInt8[], p, destructor(lib, dtor), r, m, false)
end

@noinline _refuse_unwritable() = error(
    "this std::string cannot be written from Julia: its constructor or its destructor was found neither in the " *
    "wrapped library nor in the C++ runtime")

# The text of the object replaced: the old string is ended and another made in
# its place, both by the type's own functions. `x` is copied first, since it may
# be this object's own text.
function _refill!(s::StdString, x::String)
    p = address(s)
    m = s.maker
    (m.ptr == C_NULL || s.dtor == C_NULL) && _refuse_unwritable()
    GC.@preserve s begin
        ccall(s.dtor, Cvoid, (Ptr{Cvoid},), p)
        _construct!(m, p, x) && return s
        # The object has to be one whatever happens. An empty string takes no memory.
        _construct!(m, p, "")
        error("making a C++ std::string of $(sizeof(x)) byte(s) threw a C++ exception; the string is now empty")
    end
end

const _Text = Union{AbstractString,AbstractVector{UInt8}}
_text(x::AbstractString) = String(x)::String
_text(x::AbstractVector{UInt8}) = String(collect(x))        # `String` takes the memory of the vector it is given

Base.getindex(s::StdString) = String(s)
Base.setindex!(s::StdString, x::_Text) = _refill!(s, _text(x))
Base.append!(s::StdString, xs::_Text...) = _refill!(s, string(String(s), map(_text, xs)...))

@noinline _refuse_ended() = throw(ArgumentError(
    "this std::string was released with RepliBuild.release!, and is no longer an object"))

"The address of the C++ object `s` holds. Valid while `s` is reachable; keep it so with `GC.@preserve`."
@inline address(s::StdString) = (p = s.ptr; p == C_NULL && _refuse_ended(); p)

"Whether `s` is still an object: not released."
isalive(s::StdString) = s.ptr != C_NULL

Base.unsafe_convert(::Type{Ptr{Cvoid}}, s::StdString) = address(s)

@inline _characters(s::StdString) = _characters(address(s), s.reader)

Base.String(s::StdString) = GC.@preserve s ((d, n) = _characters(s); unsafe_string(d, n))
Base.ncodeunits(s::StdString) = GC.@preserve s _characters(s)[2]
Base.codeunit(::StdString) = UInt8
function Base.codeunit(s::StdString, i::Int)
    GC.@preserve s begin
        (d, n) = _characters(s)
        1 <= i <= n || throw(BoundsError(s, i))
        return unsafe_load(d, i)
    end
end
# UTF-8 as `String` reads it, over the few bytes around `i` that decide it: a
# character is at most four bytes, and whether `i` starts one depends on at
# most the three before it.
function Base.isvalid(s::StdString, i::Int)
    GC.@preserve s begin
        (d, n) = _characters(s)
        1 <= i <= n || return false
        k = max(1, i - 3)
        return isvalid(unsafe_string(d + (k - 1), min(n, i + 3) - k + 1), i - k + 1)
    end
end
function Base.iterate(s::StdString, i::Int = 1)
    GC.@preserve s begin
        (d, n) = _characters(s)
        i > n && return nothing
        (c, j) = iterate(unsafe_string(d + (i - 1), min(4, n - i + 1)))
        return (c, i + j - 1)
    end
end
Base.show(io::IO, s::StdString) =
    isalive(s) ? print(io, "StdString(", repr(String(s)), ")") : print(io, "StdString(<released>)")

# A lasting string where a parameter's temporary would be built: the object
# itself, never a copy and never ended by the call. Only where it is of the
# position's type: the destructor that ends it is the one the position would
# end a temporary with.
string_arg(x::StdString, bytes::Int, lib::AbstractString, ctor::AbstractString, takes_allocator::Bool,
           dtor::AbstractString, fname::AbstractString) = _held_arg(x, lib, dtor, fname)
string_arg(x::StdString, bytes::Int, lib::AbstractString, builder::Builder, dtor::AbstractString,
           fname::AbstractString) = _held_arg(x, lib, dtor, fname)
function _held_arg(x::StdString, lib::AbstractString, dtor::AbstractString, fname::AbstractString)
    p = address(x)
    destructor(lib, dtor) == x.dtor ||
        throw(ArgumentError("$fname: this std::string is of another string type than the function takes " *
                            "(another allocator); make one with the `std_string` of the module that wraps " *
                            "the function."))
    return StringArg(nothing, p, C_NULL, x)
end

"""
    by_value(x)

What a wrapper hands `string_arg` where C++ takes a `std::string` BY VALUE: a
`StdString` as its text, so the call gets a temporary copy built and ended as
a Julia string's is, and the caller's string is left as it was whatever the
callee does with its parameter (moves out of it, changes it). C++ copies a
named string there too. Anything else is returned as it is, inlined, so the
argument path of a `String`, a `Ptr` or a `CppString` holds nothing new.
"""
@inline by_value(x) = x
by_value(x::StdString) = String(x)

"""
    kept_string(x, fname, maker) -> x

What a wrapper does first with an argument where the function keeps a
reference to the `std::string` it is given: C++ says so by deleting the
overload that takes a temporary (`f(const std::string&&) = delete`). A Julia
string would be built into a temporary the wrapper ends when the call
returns, which is the call C++ refuses, and what the function kept would point
at freed memory: so it is an `ArgumentError` naming `maker`, the function that
makes a string that lasts. A `StdString` (what `maker` returns), a pointer to
an existing object and anything else pass as they always did.

The refusal is out of line, so the argument path holds nothing new for a
`Ptr` or a `StdString` (`JITManager.cstring_arg`'s docstring).
"""
@inline kept_string(x, fname::AbstractString, maker::AbstractString) = x
@inline kept_string(x::StdString, fname::AbstractString, maker::AbstractString) = x
@inline kept_string(x::AbstractString, fname::AbstractString, maker::AbstractString) =
    _refuse_temporary(x, fname, maker)

@noinline _refuse_temporary(x, fname, maker) = throw(ArgumentError(
    "$fname keeps a reference to the std::string it is given (C++ deletes its overload for a temporary, " *
    "so that one cannot be passed), and a `$(nameof(typeof(x)))` would become a std::string that ends " *
    "when the call returns. Make one that lasts, `s = $maker(text)`, keep `s` for as long as the " *
    "object uses it, and pass `s`."))

"""
    kept_by_view(x, fname, maker, view) -> x

`kept_string` where the function makes or sets a view of characters (C++ `view`, which
the build's compiler said keeps a pointer and a count and owns nothing) from a string
object: a view built from a string always points at that string's characters, deleted
overload or none. The same refusal of a Julia string, and the same things pass.
"""
@inline kept_by_view(x, fname, maker, view) = x
@inline kept_by_view(x::StdString, fname, maker, view) = x
@inline kept_by_view(x::AbstractString, fname, maker, view) = _refuse_viewed_temporary(x, fname, maker, view)

@noinline _refuse_viewed_temporary(x, fname, maker, view) = throw(ArgumentError(
    "$fname keeps the address of the string it is given (a C++ `$view` is a view: it points at characters and " *
    "owns none), and a `$(nameof(typeof(x)))` would become a C++ string that ends when the call returns. Make one " *
    "that lasts, `s = $maker(text)`, keep `s` for as long as the `$view` is used, and pass `s`. A function that " *
    "takes a `$view` takes the Julia string itself."))

"""
    kept_characters(x, fname, view) -> x

What a wrapper does first with an argument whose characters a view of characters (C++
`view`) is made over: a `const char*`, or another view. The characters of a `String` are
the caller's own, good for as long as the caller keeps it, and it passes. Any other string
(a `SubString`, a `StdString`) goes there as a copy nothing holds after the call, and is an
`ArgumentError`. A pointer, a buffer and anything else pass.
"""
@inline kept_characters(x, fname, view) = x
@inline kept_characters(x::String, fname, view) = x
@inline kept_characters(x::AbstractString, fname, view) = _refuse_copied_characters(x, fname, view)

@noinline _refuse_copied_characters(x, fname, view) = throw(ArgumentError(
    "$fname keeps the address of the characters it is given (a C++ `$view` is a view: it points at characters and " *
    "owns none), and a `$(nameof(typeof(x)))` is passed there as a copy that ends when the call returns. Make a " *
    "`String` of it, `s = String(text)`, pass `s`, and keep it (`GC.@preserve s`) for as long as the `$view` is used."))

# ── A view of characters built from a Julia string (2026-12-05) ──────────────

"""
    TextView

A view of characters (`std::string_view`, a library's own) built from a Julia
string for the length of one call: `slot` holds the view object, `keep` is the
`String` it points into. Both live as long as this object, which the wrapper
holds across the call. Nothing is ended: a view is trivially destructible,
which is part of what the build's compiler said of the type.
"""
mutable struct TextView
    slot::Vector{UInt8}
    keep::String
end

"""
    view_arg(x, bytes, lib, symbol, fname)

What a wrapper passes where C++ takes a view of characters by value or by
`const&`. A Julia string becomes a `TextView`: an object of `bytes` bytes
built by `symbol`, the function the build compiled into `lib` for the type
(`OwnershipUnit`, `replibuild_own_view_<n>`: a placement new from a pointer
and a count, `int symbol(void* slot, const char* p, size_t n)`), over the
string's own bytes. No NUL is needed and none is refused: a view carries its
length. Anything else is returned as it is, and goes where it always went.

The view points into the Julia string, so it is good for the call and no
longer: a function that keeps the view keeps a pointer into memory Julia may
free, as with a `const char*`.
"""
view_arg(x, bytes::Int, lib, symbol, fname) = x
function view_arg(x::AbstractString, bytes::Int, lib::AbstractString, symbol::AbstractString, fname::AbstractString)
    c = destructor(lib, symbol)
    c == C_NULL &&
        error("$fname: `$lib` has no `$symbol`, the function its wrapper builds a view of characters " *
              "with. The wrapper and the library are not from the same build: run RepliBuild.build and " *
              "RepliBuild.wrap again.")
    s = String(x)
    slot = zeros(UInt8, max(bytes, 1))
    status = GC.@preserve s slot ccall(c, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t),
                                       pointer(slot), pointer(s), sizeof(s))
    status == 0 ||
        error("$fname: `$symbol` built no view of characters (status $status); the function was not called.")
    return TextView(slot, s)
end

"What a by-reference parameter is given: the address of the view `view_arg` built, or anything else as it is."
view_pointer(v::TextView) = Ptr{Cvoid}(pointer(v.slot))
view_pointer(x) = x

"""
    view_value(T, v)

What a by-value parameter of the wrapper's type `T` is given: the view
`view_arg` built, read as a `T` (the wrapper's struct is the C layout, and a
view is its bytes), or anything else as it is.
"""
function view_value(::Type{T}, v::TextView) where {T}
    (isbitstype(T) && sizeof(T) == length(v.slot)) ||
        error("RepliBuild: a view of characters of $(length(v.slot)) bytes cannot be passed as `$T` " *
              "($(isbitstype(T) ? sizeof(T) : "not plain data") bytes). The wrapper and the library are not " *
              "from the same build: run RepliBuild.build and RepliBuild.wrap again.")
    return GC.@preserve v unsafe_load(Ptr{T}(pointer(v.slot)))
end
view_value(::Type{T}, x) where {T} = x

# ── ...and one C++ hands to Julia, read into a String (2026-12-23) ────────────

"The convention of the functions that build and read a view of characters (`OwnershipUnit.VIEW_VERSION`, which is this number)."
const VIEW_CONVENTION = 2

"The conventions this runtime serves. A library built at 1 has the builder and no reader: a view it returns stays its struct."
const VIEW_SERVED = 1:2

"""
    read_view(p, lib, symbol, fname) -> String

The characters of the C++ view of characters at address `p` (`std::string_view`, a
library's own), copied: they are somebody else's, and nothing says for how long.
`symbol` is the function the build compiled into `lib` for the type
(`replibuild_own_viewread_<n>`: `int symbol(const void* o, const char** p, size_t* n)`,
its `data()` and `size()`). Every byte is kept, a NUL among them; a view of nothing,
whatever its `data()`, is `""`.
"""
function read_view(p::Ptr, lib::AbstractString, symbol::AbstractString, fname::AbstractString)::String
    p == C_NULL && error("$fname: the library returned a null reference where a view of characters was expected.")
    c = destructor(lib, symbol)
    c == C_NULL && _no_view_reader(lib, symbol, fname)
    return read_view(p, c, fname)
end
function read_view(p::Ptr, reader::Ptr{Cvoid}, fname)::String
    (data, len) = _view_extent(p, reader, fname)
    len == 0 && return ""
    data == C_NULL && error("$fname: a C++ view of $(Int(len)) character(s) points at none (its `data()` is null).")
    return unsafe_string(data, len)
end

# Where the characters of the view at `p` are, and how many: its `data()` and `size()`.
function _view_extent(p::Ptr, reader::Ptr{Cvoid}, fname)::Tuple{Ptr{UInt8},Csize_t}
    data = Ref{Ptr{UInt8}}(C_NULL)
    len = Ref{Csize_t}(0)
    status = ccall(reader, Cint, (Ptr{Cvoid}, Ptr{Ptr{UInt8}}, Ptr{Csize_t}), p, data, len)
    status == 0 || error("$fname: reading a C++ view of characters threw a C++ exception.")
    return (data[], len[])
end

"""
    view_characters(p, view, lib, symbol, fname) -> String

The text at `p`, a `const char*` a member of the view of characters `view` returned
(`data()`, `begin()`, `end()`; `view.ptr` is the object's address, a
`JITManager.PointerArg`): a view's characters have no terminator, so they are the ones
from `p` to the view's own end, a NUL among them. `symbol` is `read_view`'s. A pointer that
is not into the view's characters is a C string of its own.
"""
function view_characters(p::Cstring, view, lib::AbstractString, symbol::AbstractString, fname::AbstractString)::String
    c = destructor(lib, symbol)
    c == C_NULL && _no_view_reader(lib, symbol, fname)
    return view_characters(p, view, c, fname)
end
function view_characters(p::Cstring, view, reader::Ptr{Cvoid}, fname)::String
    q = Base.reinterpret(Ptr{UInt8}, p)
    GC.@preserve view begin
        (data, len) = _view_extent(view.ptr, reader, fname)
        return data <= q <= data + len ? unsafe_string(q, (data + len) - q) : unsafe_string(p)
    end
end
@noinline _no_view_reader(lib, symbol, fname) =
    error("$fname: `$lib` has no `$symbol`, the function its wrapper reads a view of characters with. The wrapper and " *
          "the library are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")

"""
    read_view_value(x, bytes, lib, symbol, fname) -> String

`read_view` for a view a call returned by value: `x` is the wrapper's struct of it,
whose `bytes` bytes are the view.
"""
function read_view_value(x, bytes::Int, lib::AbstractString, symbol::AbstractString, fname::AbstractString)::String
    (isbits(x) && sizeof(x) == bytes) ||
        error("$fname: a `$(typeof(x))` is not the $bytes bytes of the C++ view of characters it returns. The wrapper " *
              "and the library are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")
    r = Ref(x)
    return GC.@preserve r read_view(Base.unsafe_convert(Ptr{Cvoid}, r), lib, symbol, fname)
end

end # module StdStrings
