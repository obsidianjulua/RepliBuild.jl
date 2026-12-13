# =============================================================================
# A std::string a function keeps a reference to (2026-12-12). Toolchain-free.
#
# Where C++ takes `const std::string&`, the wrapper takes a Julia string and
# builds a std::string temporary it ends when the call returns. A function
# that keeps `s.data()` then holds freed memory, with no error. C++ libraries
# mark exactly that case by deleting the rvalue overload
# (`void hold(const std::string&&) = delete;`), and the wrapper made the call
# C++ refuses to compile. Two parts:
#
#   * where the class declares such a deleted twin
#     (`_kept_string_positions`, from `record_abi[class]["methods"]`'s
#     `deleted`), the wrapper refuses a Julia string with an ArgumentError
#     (`StdStrings.kept_string`), out of line;
#   * a std::string that lasts (`StdStrings.StdString`, made by a module's
#     `std_string(text)`): built by the temporary's own constructor, ended
#     once, passed as the object itself.
#
# The calls are devtests' test_string_keep_live.jl.
# =============================================================================

using Test
using RepliBuild
import Libdl
using InteractiveUtils: code_llvm

const _SK_SS = RepliBuild.StdStrings
const _SK_W = RepliBuild.Wrapper
const _SK_JM = RepliBuild.JITManager

const _SK_KEY = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _SK_STR = "NSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"
const _SK_C1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC1EPKcmRKS3_"
const _SK_D1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED1Ev"
_sk_leaf(path, ct, off; size = 8) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => size)
const _SK_LAYOUT = Dict{String,Any}("char_type" => "char",
    "destructor" => replace(_SK_D1, "D1Ev" => "D4Ev"),
    "constructor" => replace(_SK_C1, "C1E" => "C4E"), "constructor_allocator" => true,
    "leaves" => Any[_sk_leaf("_M_dataplus._M_p", "char*", 0), _sk_leaf("_M_string_length", "size_t", 8),
                    _sk_leaf("_anon1._M_local_buf", "char[16]", 16; size = 16)])

# The members of `sk::Keep` as the build records them: each kept member and
# its deleted twin, and the rows that only look like one.
_sk_row(sym; deleted = false) = Dict{String,Any}("symbol" => sym, "deleted" => deleted, "artificial" => false,
                                                 "accessibility" => "public", "virtual" => false, "pure" => false)
const _SK_HOLD = "_ZN2sk4Keep4holdERK$(_SK_STR)"
const _SK_HOLD_DEL = "_ZN2sk4Keep4holdEOK$(_SK_STR)"
const _SK_FROM = "_ZN2sk4Keep9hold_fromEiRK$(_SK_STR)"
const _SK_FROM_DEL = "_ZN2sk4Keep9hold_fromEiO$(_SK_STR)"              # `std::string&&`, the second parameter
const _SK_CTOR = "_ZN2sk4KeepC2ERK$(_SK_STR)"
const _SK_CTOR_DEL = "_ZN2sk4KeepC4EOK$(_SK_STR)"
const _SK_PAIR = "_ZN2sk4Keep4pairERK$(_SK_STR)S8_"                    # (const string&, const string&)
const _SK_PAIR_DEL = "_ZN2sk4Keep4pairERK$(_SK_STR)OS6_"               # (const string&, string&&)
const _SK_MEASURE = "_ZNK2sk4Keep7measureERK$(_SK_STR)"                # const; its twin below is not
const _SK_MEASURE_DEL = "_ZN2sk4Keep7measureEOK$(_SK_STR)"
const _SK_LOOK = "_ZN2sk4Keep4lookERK$(_SK_STR)i"                      # (const string&, int)
const _SK_LOOK_DEL = "_ZN2sk4Keep4lookEOK$(_SK_STR)l"                  # (const string&&, long): another member
const _SK_INT_DEL = "_ZN2sk4Keep4holdEOi"                              # hold(int&&): no twin of hold(string)
const _SK_RA = Dict{String,Any}(
    _SK_KEY => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => _SK_LAYOUT),
    "Keep" => Dict{String,Any}("methods" => Any[
        _sk_row(_SK_HOLD), _sk_row(_SK_HOLD_DEL; deleted = true),
        _sk_row(_SK_FROM), _sk_row(_SK_FROM_DEL; deleted = true),
        _sk_row(replace(_SK_CTOR, "C2E" => "C4E")), _sk_row(_SK_CTOR_DEL; deleted = true),
        _sk_row(_SK_PAIR), _sk_row(_SK_PAIR_DEL; deleted = true),
        _sk_row(_SK_MEASURE), _sk_row(_SK_MEASURE_DEL; deleted = true),
        _sk_row(_SK_LOOK), _sk_row(_SK_LOOK_DEL; deleted = true),
        _sk_row(_SK_INT_DEL; deleted = true)]))
_sk_func(sym; kw...) = Dict{String,Any}("mangled" => sym, (string(k) => v for (k, v) in kw)...)

# A lasting string built by the C++ runtime Julia itself loads, where it
# exports the constructor (libstdc++'s cxx11 string); elsewhere skipped.
const _SK_CXX = let found = nothing
    for p in Libdl.dllist()
        occursin(r"libstdc\+\+", basename(p)) || continue
        h = Libdl.dlopen(p; throw_error = false)
        h === nothing && continue
        if Libdl.dlsym(h, _SK_C1; throw_error = false) !== nothing && Libdl.dlsym(h, _SK_D1; throw_error = false) !== nothing
            found = p
            break
        end
    end
    found
end
# Strings nothing holds once this returns: the collector's to end.
@noinline function _sk_drop_many(mk, n)
    for _ in 1:n
        mk("y"^64)
    end
    return nothing
end

@testset "A std::string a function keeps a reference to" begin

@testset "the deleted twin is the one sign read" begin
    cache = Dict{String,Any}()
    kept(sym; kw...) = _SK_W._kept_string_positions(_sk_func(sym; kw...), _SK_RA, cache)
    @test kept(_SK_HOLD) == Set([1])
    @test kept(_SK_FROM) == Set([2])                  # `std::string&&` deleted, second parameter
    @test kept(_SK_CTOR) == Set([1])                  # a C2 definition, its twin a C4 declaration
    @test kept(_SK_PAIR) == Set([2])                  # only where the twin differs
    # Not a twin: another qualifier, another parameter beside it, another type.
    @test isempty(kept(_SK_MEASURE))
    @test isempty(kept(_SK_LOOK))
    # A free function's deleted overload leaves nothing in the debug info.
    @test isempty(kept("_ZN2sk8rememberERK$(_SK_STR)"))
    # An entry point that calls the member asks about the member: a default
    # argument's short call, and a `new` row.
    @test kept("_ZN18replibuild_default2d1EPN2sk4KeepERK$(_SK_STR)";
               default_arguments = Dict{String,Any}("of" => _SK_FROM, "omitted" => 0)) == Set([2])
    # A function standing for a virtual member (`virtual_dispatch`).
    @test kept("_ZN18replibuild_vcall2v1EPN2sk4KeepERK$(_SK_STR)";
               virtual_dispatch = Dict{String,Any}("of" => _SK_HOLD)) == Set([1])
    @test kept("_ZN14replibuild_new2n1ERK$(_SK_STR)";
               heap_constructor = Dict{String,Any}("of" => _SK_CTOR, "omitted" => 0)) == Set([1])
    # A row not marked deleted is no twin; metadata without rows says nothing.
    nodel = deepcopy(_SK_RA)
    foreach(r -> r["deleted"] = false, nodel["Keep"]["methods"])
    @test isempty(_SK_W._kept_string_positions(_sk_func(_SK_HOLD), nodel, Dict{String,Any}()))
    old = Dict{String,Any}(_SK_KEY => _SK_RA[_SK_KEY], "Keep" => Dict{String,Any}("byte_size" => "0x10"))
    @test isempty(_SK_W._kept_string_positions(_sk_func(_SK_HOLD), old, Dict{String,Any}()))
    # The old string ABI demangles to `std::string`: the same rule.
    ra_ss = Dict{String,Any}("Keep" => Dict{String,Any}("methods" => Any[
        _sk_row("_ZN2sk4Keep4holdERKSs"), _sk_row("_ZN2sk4Keep4holdEOKSs"; deleted = true)]))
    @test _SK_W._kept_string_positions(_sk_func("_ZN2sk4Keep4holdERKSs"), ra_ss, Dict{String,Any}()) == Set([1])
    # The scope of a demangled name.
    @test _SK_W._demangled_scope("sk::Keep::hold") == "sk::Keep"
    @test _SK_W._demangled_scope("ns::C<int, std::pair<a::b, c> >::operator<") == "ns::C<int, std::pair<a::b, c> >"
    @test _SK_W._demangled_scope("int ns::C::get<int>") == "ns::C"
    @test _SK_W._demangled_scope("(anonymous namespace)::K::f") == "(anonymous namespace)::K"
    @test _SK_W._demangled_scope("remember") === nothing
end

@testset "a maker per string type a parameter names" begin
    fns = Any[Dict{String,Any}("parameters" => Any[Dict{String,Any}("c_type" => "$(_SK_KEY)&")])]
    m = _SK_W._string_maker_plans(fns, _SK_RA)
    @test collect(keys(m)) == [_SK_KEY]
    @test m[_SK_KEY].name == "std_string"
    @test m[_SK_KEY].plan == (_SK_KEY, 32, _SK_C1, true, _SK_D1)
    @test m[_SK_KEY].reader isa _SK_SS.Reader
    # A name the library has is passed over.
    @test _SK_W._string_maker_plans(fns, _SK_RA; taken = Set(["std_string"]))[_SK_KEY].name == "make_std_string"
    # No parameter names it, or the metadata predates the layout: no maker.
    @test isempty(_SK_W._string_maker_plans(Any[Dict{String,Any}("parameters" => Any[])], _SK_RA))
    old = Dict{String,Any}(_SK_KEY => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20"))
    @test isempty(_SK_W._string_maker_plans(fns, old))
    # A string with an allocator of its own: built by the build's function, named apart.
    own_key = "basic_string<char, std::char_traits<char>, Arena<char> >"
    ra_own = Dict{String,Any}(own_key => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
        "string_layout" => merge(_SK_LAYOUT, Dict{String,Any}("constructor" => nothing))))
    own = Dict{String,Any}(own_key => Dict{String,Any}("string_symbol" => "replibuild_own_string_2",
                                                       "end_symbol" => "replibuild_own_end_2"))
    mo = _SK_W._string_maker_plans(Any[Dict{String,Any}("parameters" => Any[Dict{String,Any}("c_type" => "const $own_key&")])],
                                   ra_own; own_types = own)
    @test startswith(mo[own_key].name, "std_string_") && mo[own_key].name != "std_string"
    chunk = _SK_W._string_maker_chunk(mo[own_key], own_key)
    @test occursin("RepliBuild.StdStrings.Builder(\"replibuild_own_string_2\"), \"replibuild_own_end_2\"", chunk)
    @test Meta.parseall(chunk).args[end] isa Expr
end

@testset "the wrapper: refused where the twin is deleted, and nothing else moves" begin
    this = Dict{String,Any}("name" => "this", "c_type" => "sk::Keep*", "julia_type" => "Ptr{Cvoid}")
    sp(n = "s") = Dict{String,Any}("name" => n, "c_type" => "const $(_SK_KEY)&", "julia_type" => "Ref{$(_SK_KEY)}")
    meth(name, sym, ps) = Dict{String,Any}("name" => name, "mangled" => sym, "demangled" => name,
        "class" => "sk::Keep", "is_method" => true, "is_vararg" => false, "is_noexcept" => true,
        "has_object_pointer" => true, "parameters" => Any[this, ps...],
        "return_type" => Dict{String,Any}("c_type" => "void", "julia_type" => "Cvoid"))
    fns = Any[meth("hold", _SK_HOLD, [sp()]),
              meth("hold_from", _SK_FROM, [Dict{String,Any}("name" => "k", "c_type" => "int", "julia_type" => "Cint"), sp()]),
              meth("look", _SK_LOOK, [sp(), Dict{String,Any}("name" => "k", "c_type" => "int", "julia_type" => "Cint")]),
              meth("take", "_ZN2sk4Keep4takeE$(_SK_STR)",
                   [Dict{String,Any}("name" => "s", "c_type" => _SK_KEY, "julia_type" => "Any")])]
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "keepers"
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
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    meta(ra) = Dict{String,Any}("functions" => deepcopy(fns), "globals" => Dict{String,Any}(),
                                "struct_definitions" => Dict{String,Any}(), "record_abi" => deepcopy(ra))
    gen(ra) = (res = redirect_stdout(devnull) do
                   Base.invokelatest(_SK_W.generate_introspective_module_cpp, cfg, lib, meta(ra), "Keepers",
                                     _SK_W.create_type_registry(cfg), true)
               end; res isa Tuple ? String(first(res)) : String(res))
    code = gen(_SK_RA)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
    body(f) = (m = match(Regex("\\nfunction $f\\(.*?\\nend", "s"), code); m === nothing ? "" : m.match)
    @test occursin("RepliBuild.StdStrings.kept_string(s, \"sk_Keep_hold\", \"Keepers.std_string\")\n", body("sk_Keep_hold"))
    @test occursin("RepliBuild.StdStrings.kept_string(s, \"sk_Keep_hold_from\", \"Keepers.std_string\")", body("sk_Keep_hold_from"))
    @test !occursin("kept_string", body("sk_Keep_look"))
    # By value a lasting string is copied (`by_value`); at `const&` the
    # argument is passed as it is.
    @test occursin("_rb_s2 = RepliBuild.StdStrings.string_arg(RepliBuild.StdStrings.by_value(s), 32, ", body("sk_Keep_take"))
    @test !occursin("kept_string", body("sk_Keep_take"))
    for f in ("sk_Keep_hold", "sk_Keep_hold_from", "sk_Keep_look")
        @test !occursin("by_value", body(f))
        @test occursin(r"= RepliBuild\.StdStrings\.string_arg\(s, 32, ", body(f))
    end
    # The refusal comes before the string is built, so nothing is built to end.
    b = body("sk_Keep_hold")
    @test something(findfirst("kept_string", b), typemax(Int):typemax(Int)) < findfirst("string_arg", b)
    # The signature is what it was: everything else the position took passes.
    @test occursin("s::$(_SK_W._STD_STRING_PARAM)", b)
    # One maker, the lasting string's.
    @test count("\nstd_string(text::AbstractString) =", code) == 1
    @test occursin("RepliBuild.StdStrings.lasting(text, 32, LIBRARY_PATH, \"$_SK_C1\", true, \"$_SK_D1\", " *
                   "RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, ", code)
    # With no deleted twin anywhere the text differs only by the refusal lines.
    nodel = deepcopy(_SK_RA)
    foreach(r -> r["deleted"] = false, nodel["Keep"]["methods"])
    code0 = gen(nodel)
    @test !occursin("kept_string", code0)
    lines(c) = filter(l -> !occursin("Generated", l), split(c, '\n'))
    @test filter(l -> !occursin("kept_string", l), lines(code)) == lines(code0)
    @test count(l -> occursin("kept_string", l), lines(code)) == 2
    # Metadata from before the layout: no plan, no maker, no refusal.
    old = Dict{String,Any}(_SK_KEY => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20"),
                           "Keep" => _SK_RA["Keep"])
    codeo = gen(old)
    @test !occursin("std_string(text", codeo) && !occursin("kept_string", codeo)
end

@testset "the refusal: an ArgumentError, out of line" begin
    e = try _SK_SS.kept_string("abc", "M_hold", "M.std_string"); nothing catch err; err end
    @test e isa ArgumentError
    msg = sprint(showerror, e)
    @test occursin("M_hold keeps a reference to the std::string it is given", msg)
    @test occursin("`s = M.std_string(text)`", msg)
    @test_throws ArgumentError _SK_SS.kept_string(SubString("abc", 2), "f", "m")
    # What the position took passes, as itself.
    p = Ptr{Cvoid}(UInt(0x1234))
    @test _SK_SS.kept_string(p, "f", "m") === p
    @test _SK_SS.kept_string(nothing, "f", "m") === nothing
    # No GC frame on the argument path for a pointer, nor for a String, whose
    # refusal is a call out of line taking the caller's own argument.
    mod = Module(:KeptStringRoots)
    Core.eval(mod, :(import RepliBuild))
    Core.eval(mod, :(f(s) = (RepliBuild.StdStrings.kept_string(s, "f", "M.std_string"); s)))
    ir(T) = sprint(io -> code_llvm(io, mod.f, Tuple{T}; debuginfo = :none))
    @test !occursin("gcframe", ir(Ptr{Cvoid}))
    @test !occursin("gcframe", ir(String))
    @test occursin("_refuse_temporary", ir(String))
    # `by_value` is the argument itself for everything but a lasting string.
    Core.eval(mod, :(g(s) = RepliBuild.StdStrings.by_value(s)))
    irg(T) = sprint(io -> code_llvm(io, mod.g, Tuple{T}; debuginfo = :none))
    for T in (String, Ptr{Cvoid}, RepliBuild.STLWrappers.CppString)
        @test !occursin("gcframe", irg(T))
    end
    @test _SK_SS.by_value("abc") === "abc" && _SK_SS.by_value(p) === p
end

@testset "StdString: made, read, passed as itself, ended once" begin
    if _SK_CXX === nothing
        @info "no C++ runtime in this process exports libstdc++'s cxx11 string constructor: the runtime half is not run here"
        @test true
    else
        r = _SK_SS.string_reader(_SK_LAYOUT)
        @test r isa _SK_SS.Reader
        mk(t) = _SK_SS.lasting(t, 32, _SK_CXX, _SK_C1, true, _SK_D1, r)
        for text in ("abc", "x"^100, "héllo → wörld", "")
            s = mk(text)
            @test s isa AbstractString
            @test String(s) == text && s == text && text == s
            @test collect(s) == collect(text) && length(s) == length(text)
            @test [isvalid(s, i) for i in 1:ncodeunits(s)] == [isvalid(text, i) for i in 1:ncodeunits(text)]
            @test hash(s) == hash(text)
            RepliBuild.release!(s)
        end
        # Passed where a temporary would be built: the object itself, never
        # copied and never ended by the call.
        s = mk("kept")
        built = _SK_SS.RELEASES[]
        a = _SK_SS.string_arg(s, 32, _SK_CXX, _SK_C1, true, _SK_D1, "f")
        @test a.slot === nothing && _SK_SS.address(a) == _SK_SS.address(s) && a.keep === s
        _SK_SS.release!(a)
        @test _SK_SS.RELEASES[] == built && RepliBuild.isalive(s)
        @test _SK_SS.kept_string(s, "f", "m") === s
        # By value: its text, so the position builds a temporary of its own.
        bv = _SK_SS.by_value(s)
        @test bv isa String && bv == "kept"
        b = _SK_SS.string_arg(bv, 32, _SK_CXX, _SK_C1, true, _SK_D1, "f")
        @test b.slot !== nothing && _SK_SS.address(b) != _SK_SS.address(s)
        _SK_SS.release!(b)
        @test _SK_SS.RELEASES[] == built + 1 && String(s) == "kept"
        # ...but not where the position is another string type.
        e = try _SK_SS.string_arg(s, 32, _SK_CXX, _SK_C1, true, "_ZN11no_such_type4noneD1Ev", "f_other"); nothing catch err; err end
        @test e isa ArgumentError && occursin("another string type", sprint(showerror, e))
        # At a pointer position its address; where C takes characters, a copy of them.
        @test _SK_JM.pointer_arg(Ptr{_SK_JM.Opaque}, s).ptr == _SK_SS.address(s)
        c = _SK_JM.pointer_arg(Cstring, s)
        @test c.ptr != _SK_SS.address(s) && unsafe_string(Ptr{UInt8}(c.ptr)) == "kept"
        @test_throws ArgumentError _SK_JM.pointer_arg(_SK_JM.CharBuffer, s)
        @test Base.unsafe_convert(Ptr{Cvoid}, s) == _SK_SS.address(s)
        @test repr(s) == "StdString(\"kept\")"
        # Ended once, by release! or by the collector; refused after.
        ended = _SK_SS.LASTING_ENDED[]
        RepliBuild.release!(s); RepliBuild.release!(s)
        @test _SK_SS.LASTING_ENDED[] - ended == 1
        @test !RepliBuild.isalive(s) && repr(s) == "StdString(<released>)"
        @test_throws ArgumentError String(s)
        @test_throws ArgumentError _SK_SS.string_arg(s, 32, _SK_CXX, _SK_C1, true, _SK_D1, "f")
        ended = _SK_SS.LASTING_ENDED[]
        _sk_drop_many(mk, 50)
        for _ in 1:5
            GC.gc(); yield()
        end
        @test _SK_SS.LASTING_ENDED[] - ended == 50
    end
end

end # testset
