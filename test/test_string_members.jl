# =============================================================================
# A std::string that is a member of a record (2026-12-04)
#
# A record's `std::string` member is a field of bytes in the wrapper's struct.
# Those bytes mean something only where the C++ object is: libstdc++'s string
# holds a pointer to its own characters, into itself for a short one, and a
# copy of the bytes is stale as soon as the string changes. So a member is
# read from the object IN PLACE: `o.name` on an object Julia holds,
# `RepliBuild.member(p, :name)` through a pointer the library returned. A
# struct value copied out of C++ keeps the bytes.
#
# What this file holds, with no compiler:
#
#   * which members are text (`_string_member_reader`): a `basic_string<char>`
#     by value whose layout the build recorded, with any allocator; never a
#     pointer, a reference or an array of them, a wide string, a layout nobody
#     decodes;
#   * the wrapper text: one `text_members` method per struct that has one, the
#     struct itself unchanged, and nothing for metadata without the layout;
#   * the runtime, on string objects this file lays out in memory as
#     libstdc++ and libc++ do: a held object, a pointer, a record inside a
#     record, and what is refused.
#
# test_string_members_live.jl builds a library and reads its records.
# =============================================================================

using Test
using RepliBuild

const _SM_W = RepliBuild.Wrapper
const _SM_CX = RepliBuild.CxxObjects
const _SM_SS = RepliBuild.StdStrings

const _SM_STD = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _SM_OWN = "basic_string<char, std::char_traits<char>, lib::Arena<char> >"
const _SM_WIDE = "basic_string<wchar_t, std::char_traits<wchar_t>, std::allocator<wchar_t> >"

_sm_leaf(path, ct, off; size = 8) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => size)
_sm_bits(path, ct, bit, n) = Dict{String,Any}("path" => path, "c_type" => ct, "bit_size" => n, "data_bit_offset" => bit)
# What the build records for libstdc++'s string...
_sm_libstdcxx(char = "char") = Dict{String,Any}("char_type" => char,
    "leaves" => Any[_sm_leaf("_M_dataplus._M_p", "$char*", 0), _sm_leaf("_M_string_length", "size_t", 8),
                    _sm_leaf("_anon1._M_local_buf", "$char[16]", 16; size = 16)])
# ...and for libc++'s (24 bytes): the flag is bit 0, a short string's length
# the seven bits above it and its characters from byte 1; a long one's length
# at 8 and its pointer at 16.
const _SM_LIBCXX = Dict{String,Any}("char_type" => "char",
    "leaves" => Any[_sm_bits("__rep_._anon1.__l.__is_long_", "size_t", 0, 1),
                    _sm_leaf("__rep_._anon1.__l.__size_", "size_t", 8),
                    _sm_leaf("__rep_._anon1.__l.__data_", "char*", 16),
                    _sm_bits("__rep_._anon1.__s.__is_long_", "unsigned char", 0, 1),
                    _sm_bits("__rep_._anon1.__s.__size_", "unsigned char", 1, 7),
                    _sm_leaf("__rep_._anon1.__s.__data_", "char[23]", 1; size = 23)])
_sm_record(layout; bytes = "0x20") = Dict{String,Any}("byte_size" => bytes, "pass" => "reference", "scope" => "std",
                                                      "string_layout" => layout)

# Records as a wrapper emits them: the string member is a field of bytes at the
# member's offset.
struct _SMPerson
    id::Cint
    _pad_0::NTuple{4, UInt8}
    name::NTuple{32, UInt8}
    score::Cdouble
end
struct _SMTagged
    label::NTuple{32, UInt8}
    owner::_SMPerson
    note::NTuple{32, UInt8}
end
struct _SMShort            # libc++'s 24-byte string
    text::NTuple{24, UInt8}
    n::Cint
end
struct _SMEmpty end        # a placeholder for a type the wrapper does not lay out
const _SM_R = _SM_SS.Reader(:pointer_length, 0, 8)
const _SM_RXX = _SM_SS.Reader(:short_long, 16, 8, 0, 1, 1, 7)
_SM_CX.text_members(::Type{_SMPerson}) = ((:name, _SM_R),)
_SM_CX.text_members(::Type{_SMTagged}) = ((:label, _SM_R), (:note, _SM_R))
_SM_CX.text_members(::Type{_SMShort}) = ((:text, _SM_RXX),)

# A libstdc++ string written at `at`: the pointer to its characters, and their
# count. `chars` is where the characters are (the caller keeps it alive).
_sm_put!(at::Ptr, chars::Vector{UInt8}) = (unsafe_store!(Ptr{Ptr{UInt8}}(at), pointer(chars));
                                           unsafe_store!(Ptr{Csize_t}(at + 8), length(chars)); nothing)
_sm_end(p::Ptr{Cvoid})::Cvoid = nothing
function _sm_held(::Type{T}, name) where {T}
    k = _SM_CX.Kind(name, sizeof(T), 8, true, true, true, "e", "c", "m")
    k.ender = @cfunction(_sm_end, Cvoid, (Ptr{Cvoid},))
    k.process = _SM_CX._PROCESS[]
    return _SM_CX.born!(_SM_CX.slot(T, k, "unused: the kind is already resolved"))
end

@testset "A std::string that is a member of a record" begin

    ra = Dict{String,Any}(_SM_STD => _sm_record(_sm_libstdcxx()), _SM_OWN => _sm_record(_sm_libstdcxx()),
                          _SM_WIDE => _sm_record(_sm_libstdcxx("wchar_t")),
                          "basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> >" =>
                              _sm_record(_SM_LIBCXX; bytes = "0x18"))

    @testset "which members are text" begin
        reader = _SM_W._string_member_reader
        @test reader(_SM_STD, 32, ra) == _SM_R
        @test reader("const $_SM_STD", 32, ra) == _SM_R
        # The spelling a scope gives it reaches the same record.
        @test reader("std::__cxx11::$_SM_STD", 32, ra) == _SM_R
        # Its own allocator: the characters and their count are read, nothing is built.
        @test reader(_SM_OWN, 32, ra) == _SM_R
        # libc++'s.
        @test reader("basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> >", 24, ra) == _SM_RXX
        # Not text: a pointer, a reference, an array, a wide string.
        for no in ("const $_SM_STD*", "$_SM_STD&", "$_SM_STD[2]", "$_SM_STD (*)(int)", _SM_WIDE, "int", "Person",
                   "vector<$_SM_STD>", "basic_string_view<char, std::char_traits<char> >")
            @test (no, reader(no, 32, ra)) == (no, nothing)
        end
        # A size that is not the record's: the member was not held as the string.
        @test reader(_SM_STD, 24, ra) === nothing
        # Metadata from before the layout was recorded, a layout nobody decodes, no record at all.
        @test reader(_SM_STD, 32, Dict{String,Any}(_SM_STD => Dict{String,Any}("byte_size" => "0x20"))) === nothing
        odd = _sm_record(Dict{String,Any}("char_type" => "char", "leaves" => Any[_sm_leaf("p", "char*", 0)]))
        @test reader(_SM_STD, 32, Dict{String,Any}(_SM_STD => odd)) === nothing
        @test reader(_SM_STD, 32, Dict{String,Any}()) === nothing
    end

    @testset "the wrapper text" begin
        chunk = _SM_W._text_members_chunk("Person", [("name", _SM_R)])
        @test occursin("\nRepliBuild.CxxObjects.text_members(::Core.Type{Person}) = ((:name, " *
                       "RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, -1, -1, -1, 0)),)\n", chunk)
        two = _SM_W._text_members_chunk("Tagged", [("label", _SM_R), ("note", _SM_RXX)])
        @test occursin("= ((:label, RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, -1, -1, -1, 0)), " *
                       "(:note, RepliBuild.StdStrings.Reader(:short_long, 16, 8, 0, 1, 1, 7)),)\n", two)
        # It parses to one method definition, and evaluates to the tuple the runtime reads.
        ex = Meta.parse(split(strip(chunk), '\n')[end])
        @test ex.head === :(=) && ex.args[1].head === :call

        # Through the generator: a struct with a string member, one without,
        # and the members that are not text.
        member(name, c, j, off, size) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j,
                                                         "offset" => "0x" * string(off; base = 16), "size" => size)
        structs = Dict{String,Any}(
            "Person" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x30", "members" => Any[
                member("id", "int", "Cint", 0, 4), member("name", _SM_STD, _SM_STD, 8, 32),
                member("score", "double", "Cdouble", 40, 8)]),
            "Plain" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "members" => Any[
                member("a", "int", "Cint", 0, 4), member("b", "double", "Cdouble", 8, 8)]),
            "Settings" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x90", "members" => Any[
                member("title", _SM_OWN, _SM_OWN, 0, 32), member("wide", _SM_WIDE, _SM_WIDE, 32, 32),
                member("linked", "const $_SM_STD*", "Ptr{Cvoid}", 64, 8),
                member("tags", "$_SM_STD[2]", "Any", 72, 64), member("level", "int", "Cint", 136, 4)]))
        fn(name, mangled, ps) = Dict{String,Any}(
            "name" => name, "mangled" => mangled, "demangled" => name, "class" => "", "is_method" => false,
            "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => nothing,
            "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in ps],
            "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
        fns = Any[fn("score_of", "_Z8score_ofRK6Person", [("p", "const Person&", "Ref{Person}")]),
                  fn("plain_of", "_Z8plain_ofRK5Plain", [("p", "const Plain&", "Ref{Plain}")]),
                  fn("level_of", "_Z8level_ofRK8Settings", [("s", "const Settings&", "Ref{Settings}")])]
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "ppl"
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
        gen(record_abi) = (res = Base.invokelatest(_SM_W.generate_introspective_module_cpp, cfg, lib,
                     Dict{String,Any}("functions" => deepcopy(fns), "globals" => Dict{String,Any}(),
                                      "struct_definitions" => deepcopy(structs), "record_abi" => deepcopy(record_abi)),
                     "Ppl", _SM_W.create_type_registry(cfg), true);
                 res isa Tuple ? String(first(res)) : String(res))
        text = gen(ra)
        lines = [String(m.match) for m in eachmatch(r"^RepliBuild\.CxxObjects\.text_members\([^\n]*$"m, text)]
        literal = "RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, -1, -1, -1, 0)"
        @test sort(lines) == ["RepliBuild.CxxObjects.text_members(::Core.Type{Person}) = ((:name, $literal),)",
                              "RepliBuild.CxxObjects.text_members(::Core.Type{Settings}) = ((:title, $literal),)"]
        # The struct is what it was: the member is a field of bytes.
        @test occursin("struct Person\n    id::Cint\n    _pad_0::NTuple{4, UInt8}\n    name::NTuple{32, UInt8}\n    score::Cdouble\nend", text)
        @test occursin("    title::NTuple{32, UInt8}\n    wide::NTuple{32, UInt8}\n    linked::Ptr{Cvoid}\n    tags::NTuple{64, UInt8}\n", text)
        # Each method comes after its struct.
        @test findfirst("struct Person\n", text).start < findfirst("text_members(::Core.Type{Person})", text).start
        ex = Meta.parseall(text)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex.args)
        # Metadata from before the layout was recorded: the wrapper it was.
        bare = Dict{String,Any}(k => filter(p -> first(p) != "string_layout", v) for (k, v) in ra)
        old = gen(bare)
        @test !occursin("text_members", old)
        # ...and the same text otherwise (the time it was written apart).
        timeless(t) = replace(t, r"^# Generated: [^\n]*$"m => "", r"\"generated_at\" => \"[^\"]*\"" => "")
        @test timeless(replace(text, r"^# std::string member\(s\) of [^\n]*\n# object Julia holds[^\n]*\nRepliBuild\.CxxObjects\.text_members[^\n]*\n\n"m => "")) == timeless(old)
    end

    @testset "a held object reads its member where it is" begin
        @test _SM_CX.text_members(Int) === () && _SM_CX.text_members(_SMEmpty) === ()
        o = _sm_held(_SMPerson, "Person")
        chars = Vector{UInt8}("héllo\0wörld")
        GC.@preserve o chars begin
            base = pointer_from_objref(o)
            unsafe_store!(Ptr{Cint}(base), Cint(7))
            unsafe_store!(Ptr{Cdouble}(base + fieldoffset(_SMPerson, 4)), 2.5)
            _sm_put!(base + fieldoffset(_SMPerson, 3), chars)
            got = o.name
            @test got == "héllo\0wörld" && got isa String
            @test pointer(got) != pointer(chars)                    # a copy
            @test (o.id, o.score) == (Cint(7), 2.5)                 # the other fields as before
            @test RepliBuild.member(o, :name) == "héllo\0wörld" && RepliBuild.member(o, :id) === Cint(7)
            @test RepliBuild.member(Ref(o), :name) == "héllo\0wörld"
            # The string changed where it is: the next read is the new one.
            other = Vector{UInt8}("changed")
            GC.@preserve other begin
                _sm_put!(base + fieldoffset(_SMPerson, 3), other)
                @test o.name == "changed"
            end
        end
        @test propertynames(o) == fieldnames(_SMPerson)
        @test_throws ErrorException o.nope
        # The bytes are still there for whoever wants them.
        @test o[] isa _SMPerson && o[].name isa NTuple{32, UInt8}
        # A released object has no members.
        RepliBuild.release!(o)
        @test_throws ArgumentError o.name
        @test_throws ArgumentError RepliBuild.member(o, :name)
    end

    @testset "through a pointer, and inside another record" begin
        mem = Ref(_SMTagged(ntuple(_ -> 0x00, 32), _SMPerson(Cint(9), ntuple(_ -> 0x00, 4), ntuple(_ -> 0x00, 32), 0.5),
                            ntuple(_ -> 0x00, 32)))
        (a, b, c) = (Vector{UInt8}("label"), Vector{UInt8}("inner " * "x"^50), Vector{UInt8}(""))
        GC.@preserve mem a b c begin
            p = Base.unsafe_convert(Ptr{_SMTagged}, mem)
            base = Ptr{Cvoid}(p)
            _sm_put!(base, a)
            _sm_put!(base + fieldoffset(_SMTagged, 2) + fieldoffset(_SMPerson, 3), b)
            _sm_put!(base + fieldoffset(_SMTagged, 3), c)
            @test RepliBuild.member(p, :label) == "label"
            @test RepliBuild.member(p, :note) == ""
            @test RepliBuild.member(p, :owner, :name) == "inner " * "x"^50
            @test RepliBuild.member(p, :owner, :id) === Cint(9)
            @test RepliBuild.member(p, :owner, :score) === 0.5
            # A record held by value comes back as its value: a copy, with the bytes.
            @test RepliBuild.member(p, :owner) isa _SMPerson
            # What cannot be read says what and why.
            for (path, why) in (((:nope,), "no field of that name"), ((:owner, :nope), "no field of that name"),
                                ((:label, :x), "no field of that name"), ((:owner, :id, :x), "no field of that name"))
                e = try RepliBuild.member(p, path...); nothing catch err; err end
                @test (path, e isa ArgumentError && occursin(why, e.msg)) == (path, true)
            end
            @test_throws ArgumentError RepliBuild.member(p)
        end
        @test_throws ArgumentError RepliBuild.member(Ptr{_SMTagged}(C_NULL), :label)
        e = try RepliBuild.member(Ptr{_SMEmpty}(1), :x); nothing catch err; err end
        @test e isa ArgumentError && occursin("does not lay out", e.msg)
    end

    @testset "libc++'s string: short in the object, long on the heap" begin
        mem = Ref(_SMShort(ntuple(_ -> 0x00, 24), Cint(3)))
        long = Vector{UInt8}("long enough to live on the heap, well past twenty-two")
        GC.@preserve mem long begin
            p = Base.unsafe_convert(Ptr{_SMShort}, mem)
            q = Ptr{UInt8}(p)
            # Short: the flag bit clear, the length in the seven bits above it, the characters from byte 1.
            unsafe_store!(q, UInt8(5 << 1))
            unsafe_copyto!(q + 1, pointer("short"), 5)
            @test RepliBuild.member(p, :text) == "short"
            # Long: the flag bit set, the length at 8, the pointer at 16.
            unsafe_store!(q, 0x01)
            unsafe_store!(Ptr{Csize_t}(q + 8), length(long))
            unsafe_store!(Ptr{Ptr{UInt8}}(q + 16), pointer(long))
            @test RepliBuild.member(p, :text) == String(copy(long))
            @test RepliBuild.member(p, :n) === Cint(3)
        end
    end
end
