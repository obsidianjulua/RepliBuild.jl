# test/test_std_strings.jl — a std::string returned by value is a Julia String
# (2026-11-13). Toolchain-free: libstdc++- and libc++-shaped metadata and bytes.
#
# The build records each by-value basic_string's layout (`Compiler._string_layout`:
# leaves with dotted paths and absolute offsets, the character type, the declared
# destructor) on its `record_abi` entry. `StdStrings.string_reader` turns that
# into a `Reader` for the two layouts that exist, and refuses anything else with
# a reason; GeneratorCpp's `_string_return_plan` decides per function, and
# `StdStrings.take_string!` reads the object where C++ built it and ends it.
# The live calls are devtests' test_sret_in_caller_buffer.jl.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _SS = RepliBuild.StdStrings
const _SW = RepliBuild.Wrapper
const _SC = RepliBuild.Compiler

_leaf(path, ct, off; size = 8) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => size)
_bits(path, ct, bit, n) = Dict{String,Any}("path" => path, "c_type" => ct, "bit_size" => n, "data_bit_offset" => bit)

# What the build records for libstdc++'s cxx11 string (read off clang 23's DWARF).
const _LIBSTDCXX = Dict{String,Any}("char_type" => "char",
    "destructor" => "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED4Ev",
    "leaves" => Any[_leaf("_M_dataplus._M_p", "char*", 0), _leaf("_M_string_length", "size_t", 8),
                    _leaf("_anon1._M_local_buf", "char[16]", 16; size = 16),
                    _leaf("_anon1._M_allocated_capacity", "size_t", 16)])
# libc++'s standard layout since LLVM 19: the long/short flag is bit 0, a short
# string's length the seven bits above it and its characters from byte 1; a long
# one's length at 8 and its data pointer at 16.
const _LIBCXX = Dict{String,Any}("char_type" => "char", "destructor" => "_ZNSt3__112basic_stringIcEED4Ev",
    "leaves" => Any[_bits("__rep_._anon1.__l.__is_long_", "size_t", 0, 1),
                    _bits("__rep_._anon1.__l.__cap_", "size_t", 1, 63),
                    _leaf("__rep_._anon1.__l.__size_", "size_t", 8),
                    _leaf("__rep_._anon1.__l.__data_", "char*", 16),
                    _bits("__rep_._anon1.__s.__is_long_", "unsigned char", 0, 1),
                    _bits("__rep_._anon1.__s.__size_", "unsigned char", 1, 7),
                    _leaf("__rep_._anon1.__s.__data_", "char[23]", 1; size = 23)])
# libc++ 23, as the build records it on Windows (MSYS2 CLANG64, read off
# test/sret_inplace_test's metadata, 2026-12-01): the same bits and bytes, but
# `__short` and `__long` keep their bitfields in an anonymous struct, so the
# flag is `__s._anon1.__is_long_`. The reader took that for a string with no
# flag, and every returned std::string stayed the C++ object on Windows.
const _LIBCXX23 = Dict{String,Any}("char_type" => "char",
    "destructor" => "_ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEED4Ev",
    "leaves" => Any[_bits("_anon1.__rep_.__s._anon1.__is_long_", "unsigned char", 0, 1),
                    _bits("_anon1.__rep_.__s._anon1.__size_", "unsigned char", 1, 7),
                    _leaf("_anon1.__rep_.__s.__padding_", "__padding<0ULL>", 0; size = 1),
                    _leaf("_anon1.__rep_.__s.__data_", "char[23]", 1; size = 23),
                    _bits("_anon1.__rep_.__l._anon1.__is_long_", "size_t", 0, 1),
                    _bits("_anon1.__rep_.__l._anon1.__cap_", "size_t", 1, 63),
                    _leaf("_anon1.__rep_.__l.__size_", "size_t", 8),
                    _leaf("_anon1.__rep_.__l.__data_", "char*", 16),
                    _leaf("_anon1.__padding1_890_", "__compressed_pair_padding<__rep, true>", 0; size = 1),
                    _leaf("_anon1.__alloc_", "allocator<char>", 0; size = 1),
                    _leaf("_anon1.__padding2_890_", "__compressed_pair_padding<std::__1::allocator<char>, true>", 0; size = 1)])

# ── A std::string parameter on a host whose C++ runtime exports no constructor (2026-12-01) ──
#
# libc++ keeps `basic_string(const char*, size_type, const allocator&)` out of
# its ABI (`_LIBCPP_HIDE_FROM_ABI`): an inline member every binary compiles for
# itself, ABI-tagged with the libc++ release (`C4B9nqe230104E…` in libc++
# 23.1.4) and exported by no `libc++.dll`. The parser did not see the tagged
# constructor (`C[124]E`), and with no image exporting it a wrapper had nothing
# to build a string with. Now the build records it, asks whether a wrapper can
# find it (`_mark_string_constructors!`), and where it cannot, compiles a
# function that builds one into the library (`OwnershipUnit.string_keys`); the
# wrapper builds through it (`StdStrings.Builder`). The testsets are at the end.

const _LIBCXX23_KEY = "basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> >"
const _LIBCXX23_C4 = "_ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC4B9nqe230104EPKcyRKS4_"
const _LIBCXX23_C1 = "_ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC1B9nqe230104EPKcyRKS4_"
const _LIBCXX23_D1 = "_ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEED1Ev"

# A function's source text from a file of src/, so a neutered definition can
# be put back exactly as it was.
function _src_function(file::String, name::String)
    src = file == joinpath("Builder", "Compiler.jl") ? compiler_source() :
          read(joinpath(pkgdir(RepliBuild), "src", file), String)
    i = findfirst("function $name(", src)
    i === nothing && error("no function $name in $file")
    j = findnext("\nend\n", src, last(i))
    return src[first(i):last(j)]
end

# Stand-ins for the two functions a built string goes through, with their C
# signatures: the build's builder (`int f(void*, const char*, size_t)`) writes
# the length into the slot and records the characters it was given; "boom"
# (4 bytes) is a constructor that threw, and "nosuch" (6) a type with no
# constructor from a pointer and a length. The destructor records the object
# it ended.
const _FAKE_BUILT = Tuple{UInt,String}[]
const _FAKE_ENDED = UInt[]
function _fake_builder(d::Ptr{Cvoid}, p::Ptr{UInt8}, n::Csize_t)::Cint
    unsafe_store!(Ptr{Csize_t}(d), n)
    push!(_FAKE_BUILT, (UInt(d), unsafe_string(p, n)))
    return n == 4 ? Cint(1) : n == 6 ? Cint(2) : Cint(0)
end
_fake_dtor(p::Ptr{Cvoid})::Cvoid = (push!(_FAKE_ENDED, UInt(p)); nothing)

# A recorded string layout as the build writes one, with its constructor.
_libcxx23_layout(; kw...) = merge(_LIBCXX23, Dict{String,Any}("constructor" => _LIBCXX23_C4, "constructor_allocator" => true,
    "destructor" => replace(_LIBCXX23_D1, "D1Ev" => "D4Ev")), Dict{String,Any}(string(k) => v for (k, v) in kw))
_libcxx23_ra(; kw...) = Dict{String,Any}(_LIBCXX23_KEY => Dict{String,Any}("pass" => "reference", "byte_size" => "0x18",
    "scope" => "std::__1", "string_layout" => _libcxx23_layout(; kw...)))

@testset "std::string returned by value is a Julia String" begin

@testset "libc++ 23: the short string's bits are one nameless struct deeper" begin
    r = _SS.string_reader(_LIBCXX23)
    @test r isa _SS.Reader
    @test r isa _SS.Reader &&
          (r.kind, r.ptr, r.len, r.flag_bit, r.short_data, r.short_len_bit, r.short_len_bits) ==
          (:short_long, 16, 8, 0, 1, 1, 7)
    # The names of the nameless levels are the build's, and are not members:
    # one, several, and the spelling beside a real member called `_anon1`.
    @test _SS._named("_anon1.__rep_.__s._anon1.__is_long_") == "__rep_.__s.__is_long_"
    @test _SS._named("__rep_._anon1.__s._anon2._anon1_.__size_") == "__rep_.__s.__size_"
    @test _SS._named("__s.__data_") == "__s.__data_"
    # A member that only looks like one stays: `_anon`, `_anonymous`, `x_anon1`.
    @test _SS._named("_anon.__s._anonymous.x_anon1.__size_") == "_anon.__s._anonymous.x_anon1.__size_"
    # The flag must still be `__s`'s: one in `__l` alone is the old refusal.
    no_short_flag = merge(_LIBCXX23, Dict{String,Any}("leaves" =>
        filter(l -> l["path"] != "_anon1.__rep_.__s._anon1.__is_long_", _LIBCXX23["leaves"])))
    @test occursin("without the `__is_long_` bit", _SS.string_reader(no_short_flag))
    # Bytes as libc++ lays them out, read through that reader.
    if r isa _SS.Reader
        sobj = zeros(UInt8, 24)
        sobj[1] = UInt8(22 << 1)                       # the longest short string
        copyto!(sobj, 2, codeunits("x"^22), 1, 22)
        GC.@preserve sobj @test _SS.read_string(pointer(sobj), r) == "x"^22
        heap = Vector{UInt8}(codeunits("y"^23))        # the shortest long one
        lobj = zeros(UInt8, 24)
        GC.@preserve heap lobj begin
            unsafe_store!(Ptr{Csize_t}(pointer(lobj)), (Csize_t(31) << 1) | 0x01)   # flag, then capacity
            unsafe_store!(Ptr{Csize_t}(pointer(lobj) + 8), length(heap))
            unsafe_store!(Ptr{Ptr{UInt8}}(pointer(lobj) + 16), pointer(heap))
            @test _SS.read_string(pointer(lobj), r) == "y"^23
        end
    end
end

@testset "the layout reader: two layouts, refusals that say why" begin
    r = _SS.string_reader(_LIBSTDCXX)
    @test r isa _SS.Reader
    @test (r.kind, r.ptr, r.len) == (:pointer_length, 0, 8)
    c = _SS.string_reader(_LIBCXX)
    @test c isa _SS.Reader
    @test (c.kind, c.ptr, c.len, c.flag_bit, c.short_data, c.short_len_bit, c.short_len_bits) ==
          (:short_long, 16, 8, 0, 1, 1, 7)
    # Refused, each with its reason, never guessed.
    @test occursin("character type is `wchar_t`", _SS.string_reader(merge(_LIBSTDCXX, Dict("char_type" => "wchar_t"))))
    @test occursin("could not be read", _SS.string_reader(Dict{String,Any}("unread" => "virtual base `X`",
                                                                          "char_type" => "char", "leaves" => Any[])))
    old_libcxx = merge(_LIBCXX, Dict{String,Any}("leaves" => filter(l -> !endswith(l["path"], "__is_long_"), _LIBCXX["leaves"])))
    @test occursin("without the `__is_long_` bit", _SS.string_reader(old_libcxx))
    @test occursin("neither libstdc++'s",
                   _SS.string_reader(Dict{String,Any}("char_type" => "char", "leaves" => Any[_leaf("p", "char*", 0)])))
    # Ubuntu 24.04's libstdc++ 13: `_Alloc_hider` is a declaration-only DIE
    # (constructor homing), so the build leaves `_M_dataplus` a leaf. Of exactly
    # pointer size it is `_M_p`, under either spelling of its type; any other
    # size is refused with the reason.
    rest = _LIBSTDCXX["leaves"][2:end]
    homed = merge(_LIBSTDCXX, Dict{String,Any}("leaves" => Any[_leaf("_M_dataplus", "_Alloc_hider", 0), rest...]))
    h = _SS.string_reader(homed)
    @test h isa _SS.Reader
    @test (h.kind, h.ptr, h.len) == (:pointer_length, 0, 8)
    # What the parser really records for a declaration-only type: size 0 (no
    # byte_size on the DIE). The span is then the distance to the next leaf.
    sized_by_next = merge(_LIBSTDCXX, Dict{String,Any}("leaves" => Any[_leaf("_M_dataplus", "_Alloc_hider", 0; size = 0), rest...]))
    h0 = _SS.string_reader(sized_by_next)
    @test h0 isa _SS.Reader
    @test (h0.kind, h0.ptr, h0.len) == (:pointer_length, 0, 8)
    # Size 0 and the next leaf 16 bytes on: not a pointer, refused with the span.
    far = merge(_LIBSTDCXX, Dict{String,Any}("leaves" => Any[_leaf("_M_dataplus", "_Alloc_hider", 0; size = 0),
                                                            _leaf("_M_string_length", "size_t", 16), rest[2:end]...]))
    @test occursin("spans 16 bytes, not a pointer", _SS.string_reader(far))
    scoped = merge(_LIBSTDCXX, Dict{String,Any}("leaves" => Any[_leaf("_M_dataplus",
                   "basic_string<char, std::char_traits<char>, std::allocator<char> >::_Alloc_hider", 0), rest...]))
    @test _SS.string_reader(scoped) isa _SS.Reader
    wide = merge(_LIBSTDCXX, Dict{String,Any}("leaves" => Any[_leaf("_M_dataplus", "_Alloc_hider", 0; size = 16), rest...]))
    @test occursin("`_Alloc_hider` has no definition", _SS.string_reader(wide))
    @test occursin("spans 16 bytes, not a pointer", _SS.string_reader(wide))
    # A leaf of another name or type is not taken for the pointer.
    other = merge(_LIBSTDCXX, Dict{String,Any}("leaves" => Any[_leaf("_M_dataplus", "size_t", 0), rest...]))
    @test occursin("neither libstdc++'s", _SS.string_reader(other))
end

@testset "reading the characters where the object is" begin
    # libstdc++, short: `_M_p` points at the object's own local buffer.
    obj = zeros(UInt8, 32)
    GC.@preserve obj begin
        base = pointer(obj)
        unsafe_store!(Ptr{Ptr{UInt8}}(base), base + 16)
        unsafe_store!(Ptr{Csize_t}(base + 8), 5)
        copyto!(obj, 17, codeunits("hello"), 1, 5)
        @test _SS.read_string(base, _SS.string_reader(_LIBSTDCXX)) == "hello"
    end
    # libc++, short: flag 0, length 3 in bits 1..7, characters from byte 1.
    sobj = zeros(UInt8, 24)
    sobj[1] = UInt8(3 << 1)
    copyto!(sobj, 2, codeunits("abc"), 1, 3)
    GC.@preserve sobj @test _SS.read_string(pointer(sobj), _SS.string_reader(_LIBCXX)) == "abc"
    # libc++, long: flag 1, length at 8, data pointer at 16.
    heap = Vector{UInt8}(codeunits("a long string on the heap"))
    lobj = zeros(UInt8, 24)
    GC.@preserve heap lobj begin
        lobj[1] = 0x01
        unsafe_store!(Ptr{Csize_t}(pointer(lobj) + 8), length(heap))
        unsafe_store!(Ptr{Ptr{UInt8}}(pointer(lobj) + 16), pointer(heap))
        @test _SS.read_string(pointer(lobj), _SS.string_reader(_LIBCXX)) == "a long string on the heap"
    end
end

@testset "per function: decoded, or the stand-in with a reason naming the type" begin
    key = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
    ra = Dict{String,Any}(key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
                                                  "string_layout" => _LIBSTDCXX))
    plan = _SW._string_return_plan(key, ra)
    @test plan isa Tuple
    @test plan[2] == "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED1Ev"   # D4 → D1
    @test _SW._string_return_plan("const std::$key", ra) isa Tuple                  # spelled qualified
    # Metadata from before the layout was recorded: a rebuild, said so.
    old = Dict{String,Any}(key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20"))
    why = _SW._string_return_plan(key, old)
    @test why isa String && occursin("std::string `$key` returned as its raw bytes", why) &&
          occursin("rebuild", why)
    # A wide string names its type and why.
    wkey = "basic_string<wchar_t, std::char_traits<wchar_t>, std::allocator<wchar_t> >"
    wra = Dict{String,Any}(wkey => Dict{String,Any}("pass" => "reference",
                                                    "string_layout" => merge(_LIBSTDCXX, Dict("char_type" => "wchar_t"))))
    @test occursin("`$wkey` returned as its raw bytes: its character type is `wchar_t`", _SW._string_return_plan(wkey, wra))
    # No destructor in the DWARF: the stand-in.
    nod = Dict{String,Any}(key => Dict{String,Any}("string_layout" => merge(_LIBSTDCXX, Dict("destructor" => nothing))))
    @test occursin("declares no destructor", _SW._string_return_plan(key, nod))
    # Not a string at all.
    @test _SW._string_return_plan("Ticket", ra) === nothing
end

# The `_string_param_plan` definition as written in GeneratorCpp.jl, for the
# negative check to put back.
function _plan_source()
    src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
    i = findfirst("function _string_param_plan(", src)
    j = findnext("\nend\n", src, last(i))
    return src[first(i):last(j)]
end

@testset "a std::string parameter takes a Julia String (2026-11-15)" begin
    key = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
    ctor = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC4EPKcmRKS3_"
    this = "$key*"

    @testset "the build picks the constructor from a pointer and a length" begin
        libstdcxx = Dict(
            ctor => [this, "const char*", "size_t", "const allocator<char>&"],
            "_ZN…C4ERKS3_" => [this, "const allocator<char>&"],                      # allocator alone
            "_ZN…C4ERKS4_" => [this, "const $key&"],                                  # copy
            "_ZN…C4EPKcRKS3_" => [this, "const char*", "const allocator<char>&"],   # no length
            "_ZN…C4EIS3_EEmcRKS3_" => [this, "size_t", "char", "const allocator<char>&"])
        pick = _SC._string_constructor(collect(keys(libstdcxx)), s -> get(libstdcxx, s, nothing))
        @test pick == (ctor, true)
        # libc++ declares the two-argument form too; it is preferred (no allocator byte).
        libcxx = merge(libstdcxx, Dict("_ZNSt3__1…C4EPKcm" => [this, "const char*", "unsigned long"]))
        @test _SC._string_constructor(collect(keys(libcxx)), s -> get(libcxx, s, nothing)) == ("_ZNSt3__1…C4EPKcm", false)
        # `char const*`, a `size_type` typedef: the same constructor.
        spelled = Dict("_ZN…C4EPKcm" => [this, "char const*", "size_type"])
        @test _SC._string_constructor(collect(keys(spelled)), s -> get(spelled, s, nothing)) == ("_ZN…C4EPKcm", false)
        # None of that shape, or no parameters known: nothing.
        @test _SC._string_constructor(["_ZN…C4ERKS4_"], s -> [this, "const $key&"]) === nothing
        @test _SC._string_constructor([ctor], s -> nothing) === nothing
        @test _SC._string_constructor(String[], s -> nothing) === nothing
        # Recorded on the layout beside the destructor.
        m(name, ct, off, size) = Dict{String,Any}("name" => name, "c_type" => ct, "offset" => off, "size" => size)
        defs = Dict{String,Dict{String,Any}}(key => Dict{String,Any}("kind" => "class", "byte_size" => "0x20",
            "template_params" => Any[Dict{String,Any}("kind" => "type", "name" => "_CharT", "type" => "char")],
            "members" => Any[m("_M_p", "char*", "0x0", 8), m("_M_string_length", "size_t", "0x8", 8)]))
        L = _SC._string_layout(key, defs, Dict{String,Any}(), "_ZN…D4Ev";
                               constructors = collect(keys(libstdcxx)), params_of = s -> get(libstdcxx, s, nothing))
        @test L["constructor"] == ctor && L["constructor_allocator"] == true
        L0 = _SC._string_layout(key, defs, Dict{String,Any}(), "_ZN…D4Ev")
        @test L0["constructor"] === nothing && L0["constructor_allocator"] === nothing
    end

    layout = merge(_LIBSTDCXX, Dict{String,Any}("constructor" => ctor, "constructor_allocator" => true))
    ra = Dict{String,Any}(key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => layout))
    c1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC1EPKcmRKS3_"
    d1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED1Ev"

    @testset "per parameter: built, passed through, or the stand-in with a reason" begin
        for t in ("const $key&", key, "const std::$key&", "std::$key", "$key const&")
            @test (t, _SW._string_param_plan(t, ra)) == (t, (key, 32, c1, true, d1))
        end
        # Not built: a pointer, a non-const reference (an out-parameter), an
        # rvalue reference, anything else.
        for t in ("$key*", "const $key*", "$key&", "$key&&", "int", "const char*", "basic_string_view<char>")
            @test (t, _SW._string_param_plan(t, ra)) == (t, nothing)
        end
        # Spelled: `C4` and `C2` become the complete-object `C1`; `C1` stays.
        @test _SW._complete_object_ctor(ctor) == c1
        @test _SW._complete_object_ctor(replace(ctor, "C4E" => "C2E")) == c1
        @test _SW._complete_object_ctor(c1) == c1
        # The stand-in, with the reason naming the type.
        old = Dict{String,Any}(key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20"))
        @test occursin("predates `string_layout`", _SW._string_param_plan("const $key&", old))
        pre = Dict{String,Any}(key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => _LIBSTDCXX))
        @test occursin("predates the recorded constructor", _SW._string_param_plan("const $key&", pre))
        nocon = Dict{String,Any}(key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
                                                         "string_layout" => merge(layout, Dict("constructor" => nothing))))
        @test occursin("declares no constructor", _SW._string_param_plan("const $key&", nocon))
        wkey = "basic_string<wchar_t, std::char_traits<wchar_t>, std::allocator<wchar_t> >"
        wra = Dict{String,Any}(wkey => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
                                                        "string_layout" => merge(layout, Dict("char_type" => "wchar_t"))))
        @test occursin("`$wkey` takes its byte stand-in: its character type is `wchar_t`", _SW._string_param_plan("const $wkey&", wra))
    end

    @testset "StdStrings.string_arg: a pointer passes through, a missing constructor is an error" begin
        lib = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
        a = _SS.string_arg(Ptr{Cvoid}(UInt(0x1234)), 32, lib, c1, true, d1, "f")
        @test _SS.address(a) == Ptr{Cvoid}(UInt(0x1234)) && a.slot === nothing
        r0 = _SS.RELEASES[]
        _SS.release!(a)
        @test _SS.RELEASES[] == r0                       # nothing to end
        # The STL wrapper's own string object passes through too, and is kept alive.
        cs = RepliBuild.STLWrappers.CppString(Ptr{Cvoid}(UInt(0x4321)), false, Dict{String,String}())
        b = _SS.string_arg(cs, 32, lib, c1, true, d1, "f")
        @test _SS.address(b) == Ptr{Cvoid}(UInt(0x4321)) && b.slot === nothing && b.keep === cs
        _SS.release!(b)
        @test _SS.RELEASES[] == r0
        @test occursin("CppString", _SW._STD_STRING_PARAM)
        err = try
            _SS.string_arg("abc", 32, lib, "_ZN11no_such_type4noneC1EPKcmRKS_", true, "_ZN11no_such_type4noneD1Ev", "f_without_ctor")
            nothing
        catch e; e; end
        @test err isa ErrorException
        @test occursin("f_without_ctor: cannot pass a Julia string", sprint(showerror, err))
        @test occursin("_ZN11no_such_type4noneC1EPKcmRKS_", sprint(showerror, err))
    end

    @testset "the wrapper: the spelling, the body, the const char* sibling" begin
        fn(name, mangled, ps) = Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => name,
            "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => false,
            "has_object_pointer" => nothing,
            "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in ps],
            "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
        fns = Any[fn("kind_of", "_Z7kind_ofRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE", [("s", "const $key&", "Ref{$key}")]),
                  fn("kind_of", "_Z7kind_ofPKc", [("s", "const char*", "Cstring")]),
                  fn("str_size_v", "_Z10str_size_vNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE", [("s", key, "Any")]),
                  fn("two", "_Z3twoRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEES4_", [("a", "const $key&", "Ref{$key}"), ("b", key, "Any")])]
        fns[3]["is_noexcept"] = true                     # a noexcept function takes the thunk anyway
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "strparams"
        root = "$(escape_string(dir))"
        [link]
        enable_lto = false
        [wrap]
        language = "cpp"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
        meta(r) = Dict{String,Any}("functions" => deepcopy(fns), "globals" => Dict{String,Any}(),
                                   "struct_definitions" => Dict{String,Any}(), "record_abi" => r)
        gen(r) = (res = _SW.generate_introspective_module_cpp(cfg, lib, meta(r), "StrParams",
                                                              _SW.create_type_registry(cfg), true);
                  res isa Tuple ? String(first(res)) : String(res))
        code = gen(ra)
        ex = Meta.parseall(code)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
        chunk(f) = (m = match(Regex("function $f\\(.*?\\nend", "s"), code); m === nothing ? "" : m.match)
        # The spelling, in the loop and in the prediction: two methods of kind_of.
        @test occursin("function kind_of(s::$(_SW._STD_STRING_PARAM))", code)
        @test occursin("function kind_of(s::Cstring)", code) || occursin("function kind_of(s::Any)", code)
        @test length(collect(eachmatch(r"\nfunction kind_of\(", code))) == 2
        @test allunique(_SW._method_sig_keys(code))
        # The body: built before the call, its address the argument, ended in a finally.
        c = chunk("str_size_v")
        # By value (2026-12-12): a lasting string is copied there (`by_value`).
        @test occursin("_rb_s1 = RepliBuild.StdStrings.string_arg(RepliBuild.StdStrings.by_value(s), 32, LIBRARY_PATH, \"$c1\", true, \"$d1\", \"str_size_v\")", c)
        @test occursin("(try GC.@preserve _rb_s1 RepliBuild.JITManager.invoke(", c)
        @test occursin("RepliBuild.StdStrings.address(_rb_s1)) finally RepliBuild.StdStrings.release!(_rb_s1) end)", c)
        @test occursin("[Tier 2]", c)                     # noexcept, and still the thunk
        c2 = chunk("two")
        @test occursin("_rb_s1 = RepliBuild.StdStrings.string_arg(a, ", c2) &&
              occursin("_rb_s2 = RepliBuild.StdStrings.string_arg(RepliBuild.StdStrings.by_value(b), ", c2)
        @test occursin("GC.@preserve _rb_s1 _rb_s2 ", c2)
        @test occursin("finally RepliBuild.StdStrings.release!(_rb_s1); RepliBuild.StdStrings.release!(_rb_s2) end)", c2)
        # Old metadata: today's spelling, the reason beside the call.
        old = Dict{String,Any}(key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20"))
        code0 = gen(old)
        @test !occursin("string_arg", code0) && !occursin(_SW._STD_STRING_PARAM, code0)
        @test occursin("# std::string `$key` takes its byte stand-in: the metadata predates `string_layout`", code0)
        # A constructor no image exports (2026-12-01): the same spelling and
        # body, built by the function the build compiled for the type, which
        # the metadata's `ownership` names.
        unbound = Dict{String,Any}(key => merge(ra[key], Dict{String,Any}(
            "string_layout" => merge(layout, Dict{String,Any}("constructor_bound" => false)))))
        own = Dict{String,Any}("types" => Dict{String,Any}(key => Dict{String,Any}(
                                   "end_symbol" => "replibuild_own_end_1", "string_symbol" => "replibuild_own_string_1")),
                               "skipped" => Any[])
        codeb = (res = _SW.generate_introspective_module_cpp(cfg, lib, merge(meta(unbound), Dict{String,Any}("ownership" => own)),
                                                             "StrParams", _SW.create_type_registry(cfg), true);
                 res isa Tuple ? String(first(res)) : String(res))
        @test occursin("function kind_of(s::$(_SW._STD_STRING_PARAM))", codeb)
        @test occursin("_rb_s1 = RepliBuild.StdStrings.string_arg(RepliBuild.StdStrings.by_value(s), 32, LIBRARY_PATH, " *
                       "RepliBuild.StdStrings.Builder(\"replibuild_own_string_1\"), \"$d1\", \"str_size_v\")", codeb)
        @test !occursin(c1, codeb)
        # ...and without one, the reason beside the call, the old spelling.
        coden = gen(unbound)
        @test !occursin("string_arg", coden)
        @test occursin("# std::string `$key` takes its byte stand-in: neither the library nor the C++ runtime exports " *
                       "its constructor `$c1`, and this build compiled no function that builds one in its place", coden)
        # Negative check: the plan neutered is the old wrapper, byte for byte.
        @eval _SW _string_param_plan(::AbstractString, record_abi; kw...) = nothing
        try
            res = Base.invokelatest(_SW.generate_introspective_module_cpp, cfg, lib, meta(ra), "StrParams",
                                    _SW.create_type_registry(cfg), true)
            code1 = res isa Tuple ? String(first(res)) : String(res)
            @test !occursin("string_arg", code1)
            @test occursin("function kind_of(s::Any)", code1) || occursin("function kind_of(s::Ref{", code1)
        finally
            # Restored from the file: the definition is longer than a line.
            Base.include_string(_SW, _plan_source())
        end
        @test Base.invokelatest(_SW._string_param_plan, "const $key&", ra) isa Tuple
    end
end

@testset "the destructor: the library's handle, then the C++ runtime by host" begin
    @test isempty(_SS.cxx_runtime_libraries(:sysv))
    @test isempty(_SS.cxx_runtime_libraries(:aapcs64))
    @test _SS.cxx_runtime_libraries(:win64) == ["libc++.dll", "libstdc++-6.dll"]
    # A symbol nothing defines: C_NULL, never an error.
    lib = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
    @test _SS.destructor(lib, "_ZN11no_such_type4noneD1Ev") == C_NULL
    # And with none, the stand-in comes back with a warning naming the function, once.
    slot = Ref(ntuple(i -> UInt8(i), 32))
    @test_logs (:warn, r"f_without_dtor: std::string returned as its raw bytes") begin
        @test _SS.take_string!(slot, _SS.string_reader(_LIBSTDCXX), lib, "_ZN11no_such_type4noneD1Ev",
                               "f_without_dtor") == slot[]
    end
    @test_logs _SS.take_string!(slot, _SS.string_reader(_LIBSTDCXX), lib, "_ZN11no_such_type4noneD1Ev",
                                "f_without_dtor")
end

@testset "the build records the layout, through bases and unions" begin
    # libstdc++'s string as `parse_dwarf_dump`'s toolchain table holds it.
    m(name, ct, off, size) = Dict{String,Any}("name" => name, "c_type" => ct, "offset" => off, "size" => size)
    key = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
    defs = Dict{String,Dict{String,Any}}(
        key => Dict{String,Any}("kind" => "class", "byte_size" => "0x20",
                                "template_params" => Any[Dict{String,Any}("kind" => "type", "name" => "_CharT", "type" => "char")],
                                "members" => Any[m("_M_dataplus", "_Alloc_hider", "0x0", 8),
                                                 m("_M_string_length", "size_t", "0x8", 8),
                                                 m("_anon1", "_anon_u", "0x10", 16)]),
        "_Alloc_hider" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x8",
                                           "members" => Any[m("_M_p", "char*", "0x0", 8)],
                                           "base_classes" => Any[Dict{String,Any}("type" => "allocator<char>",
                                                                                  "offset" => 0, "virtual" => false)]),
        "_anon_u" => Dict{String,Any}("kind" => "union", "byte_size" => "0x10",
                                      "members" => Any[m("_M_local_buf", "char[16]", "0x0", 16),
                                                       m("_M_allocated_capacity", "size_t", "0x0", 8)]))
    # `allocator<char>` has no definition but one byte: an empty base.
    sizes = t -> t == "allocator<char>" ? 1 : nothing
    L = _SC._string_layout(key, defs, Dict{String,Any}(), "_ZN…D4Ev"; byte_size_of = sizes)
    @test !haskey(L, "unread")
    @test L["char_type"] == "char" && L["destructor"] == "_ZN…D4Ev"
    @test [(l["path"], l["offset"]) for l in L["leaves"]] ==
          [("_M_dataplus._M_p", 0), ("_M_string_length", 8), ("_anon1._M_local_buf", 16),
           ("_anon1._M_allocated_capacity", 16)]
    @test _SS.string_reader(L) isa _SS.Reader
    # A base with no definition and no size at all (clang emits an `extern
    # template` allocator as a declaration-only DIE under libstdc++ 13):
    # `_Alloc_hider`'s own member `_M_p` covers its whole 8 bytes, so the base
    # is empty whatever the DWARF says, and the layout reads.
    L2 = _SC._string_layout(key, defs, Dict{String,Any}(), "_ZN…D4Ev")
    @test !haskey(L2, "unread")
    @test [(l["path"], l["offset"]) for l in L2["leaves"]] == [(l["path"], l["offset"]) for l in L["leaves"]]
    @test _SS.string_reader(L2) isa _SS.Reader
    # `_Alloc_hider` itself declaration-only (what libstdc++ 13's DWARF holds;
    # the parser keeps no entry for a declaration): the walk leaves `_M_dataplus`
    # a leaf of 8 bytes, and the reader takes it for `_M_p`.
    homed = deepcopy(defs)
    delete!(homed, "_Alloc_hider")
    homed[key]["members"][1]["size"] = 0          # a declaration has no byte_size
    L4 = _SC._string_layout(key, homed, Dict{String,Any}(), "_ZN…D4Ev")
    @test !haskey(L4, "unread")
    @test [(l["path"], l["offset"], l["size"]) for l in L4["leaves"]][1] == ("_M_dataplus", 0, 0)
    r4 = _SS.string_reader(L4)
    @test r4 isa _SS.Reader
    @test (r4.kind, r4.ptr, r4.len) == (:pointer_length, 0, 8)
    # The members leave room for the base: it may carry data we cannot see,
    # so the refusal stays, and says why.
    roomy = deepcopy(defs)
    roomy["_Alloc_hider"]["byte_size"] = "0x10"
    L3 = _SC._string_layout(key, roomy, Dict{String,Any}(), nothing)
    @test occursin("base `allocator<char>` has no definition", L3["unread"])
    @test occursin("leave room", L3["unread"])
    @test isempty(L3["leaves"])
    # A string with an allocator of its own deriving from a declared-only
    # `std::allocator<char>` (`Arena<char> : std::allocator<char>`, in an
    # optimized unit without constructor homing, 2026-12-12): `Arena<char>` is
    # defined, one byte, no member, and its base has no definition. Walked
    # into, it refused the whole string; `_Alloc_hider`'s member covers it, so
    # nothing under its bases is walked, and the layout reads.
    arena = deepcopy(defs)
    arena["_Alloc_hider"]["base_classes"][1]["type"] = "Arena<char>"
    arena["Arena<char>"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0x1", "members" => Any[],
                                            "base_classes" => Any[Dict{String,Any}("type" => "allocator<char>",
                                                                                   "offset" => 0, "virtual" => false)])
    L5 = _SC._string_layout(key, arena, Dict{String,Any}(), nothing)
    @test !haskey(L5, "unread")
    @test [(l["path"], l["offset"]) for l in L5["leaves"]] == [(l["path"], l["offset"]) for l in L["leaves"]]
    @test _SS.string_reader(L5) isa _SS.Reader
    # ...where the members do not cover the record, the same base still refuses.
    arena_roomy = deepcopy(arena)
    arena_roomy["_Alloc_hider"]["byte_size"] = "0x10"
    @test occursin("base `allocator<char>` has no definition",
                   _SC._string_layout(key, arena_roomy, Dict{String,Any}(), nothing)["unread"])
    # The coverage test itself: tiled, a gap, overlapping union members, no size.
    @test _SC._members_cover_record(defs["_Alloc_hider"])
    @test _SC._members_cover_record(defs["_anon_u"])
    @test !_SC._members_cover_record(roomy["_Alloc_hider"])
    @test !_SC._members_cover_record(Dict{String,Any}("members" => Any[m("x", "int", "0x0", 4)]))
    @test !_SC._members_cover_record(Dict{String,Any}("byte_size" => "0x8", "members" => Any[]))
end

# ── A std::string parameter on a host whose C++ runtime exports no constructor
# (2026-12-01); the constants and helpers are at the top of the file. ──

@testset "an ABI-tagged constructor is recognised (2026-12-01)" begin
    # A tag is `B`, a length, that many characters; tags follow one another.
    s = "_ZN2ic5PlainC4B9nqe230104Ei"
    @test _SC._after_abi_tags(s, 15) == findfirst("Ei", s).start          # past `B9nqe230104`
    @test _SC._after_abi_tags("C4B5cxx11B3fooEv", 3) == 15                # two tags
    @test _SC._after_abi_tags("C4Ev", 3) == 3                             # none
    @test _SC._after_abi_tags("C4BufferC4Ev", 3) == 3                     # `B` with no length: no tag
    @test _SC._after_abi_tags("C4B99abcE", 3) == 3                        # a length past the end: no tag
    # The marker: the first `C`/`D` marker that tags, then `E` (or `I`), follow.
    @test _SC._structor_marker(s, ("C4",)) == 13:14
    @test _SC._structor_marker("_ZN2ic5PlainC4Ei", ("C4",)) == 13:14
    @test _SC._structor_marker("_ZN8C4BufferC4Ev", ("C4",)) == 13:14      # a class named C4Buffer is no tag
    @test _SC._structor_marker("_ZN3FooC4IiEEi", ("C4",)) === nothing     # a template's `I`, only when asked
    @test _SC._structor_marker("_ZN3FooC4IiEEi", ("C4",); follow = ('E', 'I')) == 8:9
    @test _SC._structor_marker("_ZN3Foo3barEv", ("C1", "C2", "C4")) === nothing
    @test _SC._structor_marker("_ZN3FooD4B5cxx11Ev", ("D4",)) == 8:9
    # The variants and the complete-object constructor keep the tag.
    @test _SC._constructor_variants(_LIBCXX23_C4) ==
          [replace(_LIBCXX23_C4, "C4B9" => v * "B9") for v in ("C1", "C2", "C3")]
    @test _SC._constructor_variants("_ZN2ic5PlainC4Eii") == ["_ZN2ic5PlainC1Eii", "_ZN2ic5PlainC2Eii", "_ZN2ic5PlainC3Eii"]
    @test _SC._complete_object_constructor(_LIBCXX23_C4) == _LIBCXX23_C1
    @test _SC._complete_object_constructor(replace(_LIBCXX23_C4, "C4B9" => "C2B9")) == _LIBCXX23_C1
    @test _SC._complete_object_constructor(_LIBCXX23_C1) == _LIBCXX23_C1
    @test _SC._complete_object_constructor("_ZN3Foo3barEv") == "_ZN3Foo3barEv"
    @test _SW._complete_object_ctor(_LIBCXX23_C4) == _LIBCXX23_C1             # the generator's is the build's
    # libc++ 23 declares only the allocator form, tagged: the one picked.
    this = "$(_LIBCXX23_KEY)*"
    decl = Dict(_LIBCXX23_C4 => [this, "const char*", "size_t", "const allocator<char>&"],
                replace(_LIBCXX23_C4, "EPKcyRKS4_" => "ERKS5_") => [this, "const $(_LIBCXX23_KEY)&"],
                replace(_LIBCXX23_C4, "EPKcyRKS4_" => "Ev") => [this])
    @test _SC._string_constructor(collect(keys(decl)), s -> get(decl, s, nothing)) == (_LIBCXX23_C4, true)

    # Through the parser: the vendored dump with one constructor spelled the
    # way libc++ spells its own. Before, `C[124]E` missed it, and the record
    # had no row for it.
    dump = read(joinpath(@__DIR__, "fixtures", "inline_ctor.readelf.txt"), String)
    tag = "_ZN2ic5PlainC4B9nqe230104Eii"
    @test occursin("_ZN2ic5PlainC4Eii", dump)
    rows(d) = sort!(String[String(r["symbol"]) for r in _SC.parse_dwarf_dump(d)[5]["Plain"]["constructors"]])
    @test rows(dump) == ["_ZN2ic5PlainC4Ei", "_ZN2ic5PlainC4Eii"]
    @test rows(replace(dump, "_ZN2ic5PlainC4Eii" => tag)) == ["_ZN2ic5PlainC4B9nqe230104Eii", "_ZN2ic5PlainC4Ei"]

    # Negative check: the marker neutered to the untagged reading is the old
    # parser, which drops the tagged row (and the tagged variants).
    @eval _SC function _structor_marker(sym::AbstractString, markers; follow = ('E',))
        s = String(sym)
        for i in 1:ncodeunits(s)-2
            (s[i:i+1] in markers && Char(codeunit(s, i + 2)) in follow) && return i:i+1
        end
        return nothing
    end
    try
        @test Base.invokelatest(rows, replace(dump, "_ZN2ic5PlainC4Eii" => tag)) == ["_ZN2ic5PlainC4Ei"]
        @test Base.invokelatest(_SC._complete_object_constructor, _LIBCXX23_C4) == _LIBCXX23_C4
    finally
        Base.include_string(_SC, _src_function(joinpath("Builder", "Compiler.jl"), "_structor_marker"))
    end
    @test Base.invokelatest(rows, replace(dump, "_ZN2ic5PlainC4Eii" => tag)) == ["_ZN2ic5PlainC4B9nqe230104Eii", "_ZN2ic5PlainC4Ei"]
end


@testset "whether a wrapper can find the constructor is asked, and recorded (2026-12-01)" begin
    wkey = replace(_LIBCXX23_KEY, "char" => "wchar_t")
    wc4 = replace(_LIBCXX23_C4, "IcNS_11char_traitsIcEENS_9allocatorIcEEEC4" => "IwNS_11char_traitsIwEENS_9allocatorIwEEEC4",
                  "EPKcy" => "EPKwy")
    fresh() = merge(_libcxx23_ra(),
        Dict{String,Any}(wkey => Dict{String,Any}("pass" => "reference", "byte_size" => "0x18",
                                                   "string_layout" => merge(_libcxx23_layout(), Dict{String,Any}("char_type" => "wchar_t",
                                                                                                                 "constructor" => wc4))),
                         "basic_string<char16_t>" => Dict{String,Any}("pass" => "reference",
                                                   "string_layout" => merge(_libcxx23_layout(), Dict{String,Any}("constructor" => nothing))),
                         "Plain" => Dict{String,Any}("pass" => "value")))
    asked = Any[]
    # libc++: no image exports the complete-object variant. Asked once, for
    # every string's `C1`, ABI tags kept, sorted; a string with no recorded
    # constructor is not asked about and not marked.
    ra = _SC._mark_string_constructors!(fresh(), names -> (push!(asked, names); Set{String}()))
    @test asked == [sort!([_LIBCXX23_C1, _SC._complete_object_constructor(wc4)])]
    @test ra[_LIBCXX23_KEY]["string_layout"]["constructor_bound"] === false
    @test ra[wkey]["string_layout"]["constructor_bound"] === false
    @test !haskey(ra["basic_string<char16_t>"]["string_layout"], "constructor_bound")
    @test !haskey(ra["Plain"], "string_layout")
    # libstdc++: the C++ runtime exports it.
    ra = _SC._mark_string_constructors!(fresh(), names -> Set{String}(names))
    @test ra[_LIBCXX23_KEY]["string_layout"]["constructor_bound"] === true
    # Could not look: nothing is marked, and the wrapper does what it did.
    ra = _SC._mark_string_constructors!(fresh(), names -> nothing)
    @test !haskey(ra[_LIBCXX23_KEY]["string_layout"], "constructor_bound")
    # No string at all: nothing is asked.
    empty!(asked)
    _SC._mark_string_constructors!(Dict{String,Any}("Plain" => Dict{String,Any}()), names -> (push!(asked, names); nothing))
    @test isempty(asked)

    # The question itself, for what the wrapper finds at run time: the
    # library's own handle, then the C++ runtime. Asked of Julia's own
    # library, which every host has, and answered from its dynamic table: a
    # host with no tool that reads one answers "could not look".
    lib = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
    if _SC._runtime_defined_names(lib) === nothing
        @info "no tool here reads a library's dynamic table: the lookup answers `nothing`"
        @test _SC._resolves_for_wrapper(lib, ["LLVMContextCreate"]) === nothing
    else
        @test _SC._resolves_for_wrapper(lib, ["LLVMContextCreate", "_ZN11no_such_type4noneC1EPKcm"]) ==
              Set(["LLVMContextCreate"])
    end
    @test _SC._resolves_for_wrapper(joinpath(mktempdir(), "no_such_library.$(Base.Libc.Libdl.dlext)"), ["x"]) === nothing

    # Negative check: the mark neutered (every constructor taken as found) is
    # the old build, and no function is compiled in its place.
    @eval _SC _mark_string_constructors!(record_abi::AbstractDict, resolve) = record_abi
    try
        ra = Base.invokelatest(_SC._mark_string_constructors!, fresh(), names -> Set{String}())
        @test !haskey(ra[_LIBCXX23_KEY]["string_layout"], "constructor_bound")
        fns = Any[Dict{String,Any}("parameters" => Any[Dict{String,Any}("c_type" => "const $(_LIBCXX23_KEY)&")])]
        @test isempty(RepliBuild.OwnershipUnit.string_keys(fns, ra))
    finally
        Base.include_string(_SC, _src_function(joinpath("Builder", "Compiler.jl"), "_mark_string_constructors!"))
    end
    ra = Base.invokelatest(_SC._mark_string_constructors!, fresh(), names -> Set{String}())
    @test ra[_LIBCXX23_KEY]["string_layout"]["constructor_bound"] === false
end

@testset "the constructor question is answered from tables, never by loading (2026-12-02)" begin
    # From #174 the build opened the freshly linked library at every metadata
    # extraction to ask this, right after `create_library`'s own check had
    # opened and closed the same file. A library's static initializers run
    # at each load, ggml's refuses a second one, and every build of llama.cpp
    # aborted. The answer is in the symbol tables.

    # That no function asking about a built library opens it is
    # test_load_check.jl's, which reads every one of them.

    # ELF's dependency list, as GNU readelf prints the dynamic section.
    dyn = """
    Dynamic section at offset 0x2de8 contains 28 entries:
      Tag        Type                         Name/Value
     0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]
     0x0000000000000001 (NEEDED)             Shared library: [libm.so.6]
     0x0000000000000001 (NEEDED)             Shared library: [libgcc_s.so.1]
     0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
     0x000000000000000e (SONAME)             Library soname: [libpugixml.so]
     0x000000000000001d (RUNPATH)            Library runpath: [\$ORIGIN]
    """
    @test _SC._needed_sonames(dyn) == ["libstdc++.so.6", "libm.so.6", "libgcc_s.so.1", "libc.so.6"]
    @test isempty(_SC._needed_sonames("readelf: Error: Not an ELF file"))
    for (soname, runtime) in ("libstdc++.so.6" => true, "libstdc++.so" => true, "libc++.so.1" => true,
                              "libc++abi.so.1" => true, "libc.so.6" => false, "libm.so.6" => false,
                              "libgcc_s.so.1" => false, "libstdc++fs.so.1" => false,
                              "libmyc++.so.1" => false, "libc++.dll" => false)
        @test (soname, _SC._is_cxx_runtime_soname(soname)) == (soname, runtime)
    end
    # A DLL's handle reaches no dependency: nothing is read for one.
    @test isempty(_SC._needed_cxx_runtimes(joinpath(mktempdir(), "no_such_library.dll"); abi = :win64))
    @test isempty(_SC._needed_cxx_runtimes(joinpath(mktempdir(), "no_such_library.so"); abi = :sysv))

    # On a real ELF library: a constructor the C++ runtime exports is found
    # through a library that depends on that runtime, and not through one
    # that does not, whose handle would not reach it either. Julia's libLLVM
    # needs libstdc++; the libjulia loader library does not.
    llvm = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
    loader = Base.Libc.Libdl.dlpath("libjulia")
    ctor = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC1EPKcmRKS3_"
    if RepliBuild.host_record_abi() !== :win64 && _SC._runtime_defined_names(llvm) !== nothing &&
       "libstdc++.so.6" in _SC._needed_cxx_runtimes(llvm)
        @test isempty(_SC._needed_cxx_runtimes(loader))
        @test ctor in _SC._resolves_for_wrapper(llvm, [ctor])
        @test _SC._resolves_for_wrapper(loader, [ctor]) == Set{String}()
    else
        @info "no ELF library that depends on libstdc++ to ask here: the dependency half is not checked"
    end
end

@testset "a constructor no image exports: the build's function builds the string (2026-12-01)" begin
    key = _LIBCXX23_KEY
    builder = "replibuild_own_string_3"
    own = Dict{String,Any}(key => Dict{String,Any}("end_symbol" => "replibuild_own_end_3", "string_symbol" => builder))
    unbound = _libcxx23_ra(constructor_bound = false)
    for t in ("const $key&", key, "const std::__1::$key&", "$key const&")
        @test (t, _SW._string_param_plan(t, unbound; own_types = own)) == (t, (key, 24, builder, nothing, _LIBCXX23_D1))
    end
    # A pointer, a non-const reference, an rvalue reference: never built, a
    # function to build one or not.
    for t in ("$key*", "const $key*", "$key&", "$key&&", "int", "const char*")
        @test (t, _SW._string_param_plan(t, unbound; own_types = own)) == (t, nothing)
    end
    # A wide string: the reason, a function or not.
    wkey = replace(key, "char" => "wchar_t")
    wra = Dict{String,Any}(wkey => Dict{String,Any}("pass" => "reference", "byte_size" => "0x18",
        "string_layout" => _libcxx23_layout(char_type = "wchar_t", constructor_bound = false)))
    @test occursin("its character type is `wchar_t`",
                   _SW._string_param_plan("const $wkey&", wra; own_types = Dict{String,Any}(wkey => own[key])))
    # No function: the reason says the constructor is exported nowhere, and
    # why the build has none where it knows.
    why = _SW._string_param_plan("const $key&", unbound)
    @test why isa String && occursin("neither the library nor the C++ runtime exports its constructor `$(_LIBCXX23_C1)`", why) &&
          occursin("this build compiled no function that builds one", why)
    why = _SW._string_param_plan("const $key&", unbound; own_skipped = Dict{String,String}(key => "does not compile: x"))
    @test occursin("the build could not compile one in its place: does not compile: x", why)
    # The constructor found (libstdc++, or an image that exports libc++'s): its
    # `C1` by name, ABI tag and all, as before; the function is not used.
    @test _SW._string_param_plan("const $key&", _libcxx23_ra(constructor_bound = true); own_types = own) ==
          (key, 24, _LIBCXX23_C1, true, _LIBCXX23_D1)
    # Metadata from before the question: what it was.
    @test _SW._string_param_plan("const $key&", _libcxx23_ra(); own_types = own) == (key, 24, _LIBCXX23_C1, true, _LIBCXX23_D1)

    # Which strings the build compiles the function for: one a function takes
    # by `const&` or by value, whose constructor is exported nowhere.
    OU = RepliBuild.OwnershipUnit
    fn(cts...) = Dict{String,Any}("parameters" => Any[Dict{String,Any}("c_type" => c) for c in cts])
    @test OU.string_keys(Any[fn("const $key&")], unbound) == [key]
    @test OU.string_keys(Any[fn("int", key)], unbound) == [key]
    @test isempty(OU.string_keys(Any[fn("$key*"), fn("$key&"), fn("$key&&")], unbound))
    @test isempty(OU.string_keys(Any[fn("const $key&")], _libcxx23_ra(constructor_bound = true)))
    @test isempty(OU.string_keys(Any[fn("const $key&")], _libcxx23_ra()))
    @test isempty(OU.string_keys(Any[fn("const $wkey&")], wra))
    @test isempty(OU.string_keys(Any[], unbound))
end

@testset "StdStrings: a string built by the library's function, ended once (2026-12-01)" begin
    # Stand-ins for the build's two functions, with their C signatures
    # (`_fake_builder`, `_fake_dtor`, top-level: a closure is no C function on
    # every platform).
    built = empty!(_FAKE_BUILT)
    ended = empty!(_FAKE_ENDED)
    bp = @cfunction(_fake_builder, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t))
    dp = @cfunction(_fake_dtor, Cvoid, (Ptr{Cvoid},))
    r0 = _SS.RELEASES[]
    a = _SS.build_string(SubString("hello world", 1, 5), 24, bp, dp, "f")
    @test a.slot isa Vector{UInt8} && length(a.slot) == 24 && _SS.address(a) == pointer(a.slot)
    @test built == [(UInt(pointer(a.slot)), "hello")]
    @test unsafe_load(Ptr{Csize_t}(_SS.address(a))) == 5
    @test isempty(ended)
    _SS.release!(a)
    @test ended == [UInt(pointer(a.slot))] && _SS.RELEASES[] == r0 + 1
    # A constructor that threw built nothing: an error, and nothing to end.
    err = try _SS.build_string("boom", 24, bp, dp, "f_throws"); nothing catch e; e end
    @test err isa ErrorException && occursin("f_throws: the C++ std::string constructor threw", sprint(showerror, err))
    @test length(ended) == 1 && _SS.RELEASES[] == r0 + 1
    # A type with no constructor from a pointer and a length: built nothing,
    # said so, and nothing to end.
    err = try _SS.build_string("nosuch", 24, bp, dp, "f_nosuch"); nothing catch e; e end
    @test err isa ErrorException &&
          occursin("f_nosuch: cannot pass a Julia string where C++ takes this std::string: the type has no " *
                   "constructor from a pointer and a length", sprint(showerror, err))
    @test length(ended) == 1 && _SS.RELEASES[] == r0 + 1
    # A pointer and the STL wrapper's string pass through, never ended.
    lib = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
    B = _SS.Builder("replibuild_own_string_0")
    a = _SS.string_arg(Ptr{Cvoid}(UInt(0x1234)), 24, lib, B, _LIBCXX23_D1, "f")
    @test _SS.address(a) == Ptr{Cvoid}(UInt(0x1234)) && a.slot === nothing
    cs = RepliBuild.STLWrappers.CppString(Ptr{Cvoid}(UInt(0x4321)), false, Dict{String,String}())
    c = _SS.string_arg(cs, 24, lib, B, _LIBCXX23_D1, "f")
    @test _SS.address(c) == Ptr{Cvoid}(UInt(0x4321)) && c.keep === cs
    r0 = _SS.RELEASES[]
    _SS.release!(a); _SS.release!(c)
    @test _SS.RELEASES[] == r0
    # A library without the function (a wrapper from another build): an error naming it.
    err = try _SS.string_arg("abc", 24, lib, B, _LIBCXX23_D1, "f_stale"); nothing catch e; e end
    @test err isa ErrorException
    @test occursin("f_stale: `$lib` has no `replibuild_own_string_0`", sprint(showerror, err)) &&
          occursin("run RepliBuild.build and RepliBuild.wrap again", sprint(showerror, err))
end

@testset "a string the library only declares is described by the toolchain (2026-12-12)" begin
    # Under `-Xclang -fno-use-ctor-homing` a library's DWARF only declares
    # `std::__cxx11::basic_string<char>`: libstdc++ declares the instantiation
    # `extern`, and clang then describes the class where it is instantiated,
    # in libstdc++. No `string_layout`, so no return was a String, no
    # parameter took one and no member was text. The parser marks such a
    # string (`declaration_only`, with how to spell it), and
    # `_describe_declared_strings!` reads it from a unit of the toolchain
    # (`_string_probe`). Dumps vendored by test/tools/gen_declared_string_fixture.jl:
    # the library under the flag, the probe unit, and the same library under
    # constructor homing, which is the answer.
    fx(name) = read(joinpath(@__DIR__, "fixtures", "declared_string.$name.readelf.txt"), String)
    key = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
    spelling = "std::__cxx11::" * key
    (_, homing_sd, _, _, homing_abi) = _SC.parse_dwarf_dump(fx("homing"))
    probe_abi = _SC.parse_dwarf_dump(fx("probe"))[5]
    want = homing_abi[key]
    @test _SS.string_reader(want["string_layout"]) isa _SS.Reader       # the answer is one
    library() = _SC.parse_dwarf_dump(fx("library"))
    member(sd) = only(m for m in sd["Named"]["members"] if m["name"] == "name")

    @testset "the library's DWARF only declares it, and the parser says so" begin
        (_, sd, _, _, ra) = library()
        e = ra[key]
        @test e["declaration_only"] == true && e["spelling"] == spelling
        @test occursin("no definition", e["string_layout"]["unread"])
        @test isempty(e["string_layout"]["leaves"])
        @test member(sd)["size"] == 0                       # nothing measures it
        # Under homing the library defines it: nothing to ask.
        @test !haskey(want, "declaration_only")
        @test member(homing_sd)["size"] == 32
    end

    @testset "described by the toolchain, as under homing" begin
        (_, sd, _, _, ra) = library()
        asked = Ref{Any}(nothing)
        got = _SC._describe_declared_strings!(:config, ra, sd;
                                             probe = (c, s) -> (asked[] = (c, s); (probe_abi, "")))
        @test asked[] == (:config, [spelling])
        @test got == [key]
        e = ra[key]
        @test !haskey(e, "declaration_only") && !haskey(e, "spelling")
        @test e["string_layout"] == want["string_layout"]   # leaves, char type, constructor, destructor
        for f in ("byte_size", "pass", "scope", "empty")
            @test (f, get(e, f, nothing)) == (f, get(want, f, nothing))
        end
        @test _SS.string_reader(e["string_layout"]) isa _SS.Reader
        @test e["string_layout"]["char_type"] == "char"
        @test occursin(r"C4EPKcmRKS3_$", e["string_layout"]["constructor"])
        @test endswith(e["string_layout"]["destructor"], "D4Ev")
        # The member the DWARF could not size has the string's size, as under homing.
        @test member(sd)["size"] == member(homing_sd)["size"] == 32
    end

    @testset "no answer: the entry goes, and the build says so" begin
        (_, sd, _, _, ra) = library()
        said = mktemp() do path, io
            redirect_stdout(io) do
                _SC._describe_declared_strings!(:config, ra, sd;
                                                probe = (c, s) -> (nothing, "the probe unit did not build: boom"))
            end
            flush(io)
            read(path, String)
        end
        @test !haskey(ra, key)                              # what a declaration gave before
        @test member(sd)["size"] == 0
        @test count(==('\n'), said) == 1
        @test occursin(key, said) && occursin("the probe unit did not build: boom", said) &&
              occursin("not text", said)
        # An answer that does not lay the string out is no answer either.
        (_, sd2, _, _, ra2) = library()
        hollow = Dict{String,Any}(key => Dict{String,Any}("byte_size" => "0x20",
                                                          "string_layout" => Dict{String,Any}("leaves" => Any[])))
        @test redirect_stdout(devnull) do
            _SC._describe_declared_strings!(:config, ra2, sd2; probe = (c, s) -> (hollow, ""))
        end == String[]
        @test !haskey(ra2, key)
    end

    @testset "nothing declared only: the toolchain is not asked" begin
        ra = deepcopy(homing_abi)
        @test _SC._describe_declared_strings!(:config, ra, deepcopy(homing_sd);
                                             probe = (c, s) -> error("asked")) == String[]
        @test ra == homing_abi
    end

    @testset "which C types name a string" begin
        n = _SC._string_record_named
        @test n("const $key&") == key
        @test n(key) == key
        @test n("std::__cxx11::$key") == key
        @test n("$key[2]") == key
        @test n("$key&&") == key
        @test n("$key*") === nothing                        # an address, never text
        @test n("vector<$key, std::allocator<$key > >") === nothing
        @test n("basic_string_view<char, std::char_traits<char> >") === nothing
    end

    @testset "only a std:: record is the toolchain's" begin
        sc(dump) = _SC._declared_record_scope(key, _SC._die_order(dump), dump)
        decl = Dict{String,Any}("kind" => "class", "name" => key, "scope_parent" => "0x2d")
        ns(name, parent) = Dict{String,Any}("kind" => "namespace", "name" => name, "scope_parent" => parent)
        @test sc(Dict{String,Any}("0x2f" => decl, "0x2d" => ns("__cxx11", "0x2b"), "0x2b" => ns("std", nothing))) ==
              "std::__cxx11"
        @test sc(Dict{String,Any}("0x2f" => decl, "0x2d" => ns("mylib", nothing))) === false
        @test sc(Dict{String,Any}("0x2f" => Dict{String,Any}("kind" => "class", "name" => key))) === nothing
    end
end

end
