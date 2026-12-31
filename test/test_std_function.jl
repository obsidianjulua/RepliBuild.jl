# =============================================================================
# A Julia function where C++ takes a std::function (2026-12-02)
#
# A wrapped function that takes `std::function<R(A...)>` by value, by `const&`
# or by `&&` takes a Julia function. The build compiles, per such type, a
# function that makes one from a C function and a context
# (`OwnershipUnit.FN_PREAMBLE`), and its compiler states what the call takes
# and returns, as numbers. The wrapper has one plain C function per signature
# that takes what holds the Julia function first (never a closure made a C
# function), makes the object for the call, and ends it after.
#
# What this file holds, with no compiler:
#
#   * which C types name a `std::function`, and in which position;
#   * the build's plan and the unit's text: a row per type in every position,
#     its own preamble only in a unit that has one, the facts read off the IR;
#   * what the compiler's numbers mean (`CxxFunctions.c_type`), and what the
#     first cut refuses, by name;
#   * the C function's body (`callback`): a Julia error never leaves it; it
#     becomes a C++ exception's number, or is kept where C++ cannot throw;
#   * how long the Julia function lives: rooted until C++ counted its last
#     copy out, then let go of when the collector runs;
#   * the thunk call made collection-safe while C++ holds a Julia function;
#   * the wrapper text for made-up metadata, and that metadata with no
#     `function` facts wraps as it did.
#
# test_std_function_live.jl builds a library and calls it.
# =============================================================================

using Test
using RepliBuild

const _SF_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _SF_OWN = RepliBuild.OwnershipUnit
const _SF_CF = RepliBuild.CxxFunctions
const _SF_J = RepliBuild.JITManager
const _SF_W = RepliBuild.Wrapper

const _SF_F = "function<int (int)>"

# A C function for `_invoke_void` to call both ways: it writes what its one
# argument slot holds.
const _SF_SEEN = Ref{Cint}(0)
_sf_target(args::Ptr{Ptr{Cvoid}})::Cvoid = (_SF_SEEN[] = unsafe_load(Ptr{Cint}(unsafe_load(args))); nothing)
# ...and the two shapes a thunk with a result has: returned, or written through
# a pointer in front of the slots.
_sf_scalar(args::Ptr{Ptr{Cvoid}})::Cint = unsafe_load(Ptr{Cint}(unsafe_load(args))) + Cint(1)
_sf_record(ret::Ptr{NTuple{2, Int64}}, args::Ptr{Ptr{Cvoid}})::Cvoid =
    (x = Int64(unsafe_load(Ptr{Cint}(unsafe_load(args)))); unsafe_store!(ret, (x, 2x)); nothing)

struct _SFBoom <: Exception
    n::Int
end

# This file's stand-in for the unit's `fn_put`: what C++ does with the text a
# Julia function gives back. It records where the text was to go and what it
# was, and answers what `_SF_PUT_RC` says (1: the copy threw).
const _SF_PUT = Any[]
const _SF_PUT_RC = Ref{Cint}(0)
_sf_put(to::Ptr{Cvoid}, p::Ptr{UInt8}, n::Csize_t)::Cint =
    (_SF_PUT_RC[] == 0 && push!(_SF_PUT, (to, unsafe_string(p, n))); _SF_PUT_RC[])

# A context as `CxxFunctions._make` leaves one, with this file as C++: the
# holder's address, the copies alive, the releases counted.
function _sf_register(f)
    h = _SF_CF.Holder(f, _SF_F, true, nothing, false, false)
    ctx = Libc.malloc(_SF_CF._CTX_BYTES)
    unsafe_store!(Ptr{Ptr{Cvoid}}(ctx), pointer_from_objref(h), 1)
    unsafe_store!(Ptr{UInt}(ctx), UInt(1), 2)
    unsafe_store!(Ptr{UInt}(ctx), UInt(0), 3)
    Threads.atomic_add!(_SF_J.SAFE_CALLS, 1)
    lock(_SF_CF._LIVE_LOCK) do
        _SF_CF._LIVE[ctx] = h
        _SF_CF._arm()
    end
    return ctx
end
# A function only the registry keeps: made and registered in a frame of its
# own, which is gone when this returns. What is watched is the array it closes
# over: a closure is an immutable value, and a WeakRef to one watches a copy.
# Read in a frame of its own: `@test w.value !== nothing` leaves the value it
# compared in the testset's frame, which then keeps it.
@noinline _sf_held(w::WeakRef) = w.value !== nothing
@noinline function _sf_made()
    big = zeros(100)
    f = x -> x + length(big)
    ctx = _sf_register(f)
    return (ctx, WeakRef(big), _SF_CF.counts(f))
end

@testset "A Julia function where C++ takes a std::function" begin

    @testset "which C types name one, and how" begin
        key = _SF_FG.std_function_key
        @test key(_SF_F) == _SF_F
        @test key("const $_SF_F&") == _SF_F
        @test key("$_SF_F&&") == _SF_F
        @test key("$_SF_F&") == _SF_F
        @test key("const $_SF_F*") == _SF_F
        @test key("$_SF_F* const") == _SF_F
        @test key("std::function<void ()>") == "std::function<void ()>"
        # The arguments' own declarators are not the type's.
        @test key("const function<double (const fnl::Item &, fnl::Item *)>&") ==
              "function<double (const fnl::Item &, fnl::Item *)>"
        for no in ("int", "void", "", "function_ptr(int; int)*", "vector<std::function<int (int)> >",
                   "const $_SF_F**", "int (*)(int)", "std::functional<int>", "$_SF_F[4]")
            @test (no, key(no)) == (no, nothing)
        end
        pos = _SF_FG.std_function_position
        @test pos(_SF_F) === :value
        @test pos("const $_SF_F") === :value
        @test pos("const $_SF_F&") === :const_ref
        @test pos("$_SF_F const&") === :const_ref
        @test pos("$_SF_F&") === :ref
        @test pos("$_SF_F&&") === :rvalue_ref
        @test pos("const $_SF_F*") === :pointer
        @test pos("$_SF_F* const") === :pointer
    end

    @testset "the build's plan: a row in every position" begin
        fn(mangled, demangled, ret, ps) = Dict{String,Any}(
            "mangled" => mangled, "demangled" => demangled,
            "return_type" => Dict{String,Any}("c_type" => ret),
            "parameters" => Any[Dict{String,Any}("name" => "a$i", "c_type" => c) for (i, c) in enumerate(ps)])
        ra = Dict{String,Any}(_SF_F => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "scope" => "std"))
        fns = Any[
            fn("_Z5applySt8functionIFiiEEi", "apply(std::function<int (int)>, int)", "int", [_SF_F, "int"]),
            fn("_Z4eachRKSt8functionIFviEEi", "each(std::function<void (int)> const&, int)", "int",
               ["const function<void (int)>&", "int"]),
            fn("_Z5twicev", "twice()", "const $_SF_F*", String[]),
            fn("_Z4foldOSt8functionIFdddEE", "fold(std::function<double (double, double)>&&)", "double",
               ["function<double (double, double)>&&"]),
            fn("_Z5plaini", "plain(int)", "int", ["int"])]
        plan = _SF_OWN.plan(fns, Dict{String,Any}(), ra; demangle = identity)
        rows = plan["candidates"]
        keys_ = sort!(unique(String[r["key"] for r in rows]))
        @test keys_ == ["function<double (double, double)>", _SF_F, "function<void (int)>"]
        @test all(r -> get(r, "function", false) == true, rows)
        # Only what nothing crosses by value exists for the two functions alone.
        only_fn(k) = unique(Bool[get(r, "function_only", false) == true for r in rows if r["key"] == k])
        @test only_fn(_SF_F) == [false]
        @test only_fn("function<void (int)>") == [true]
        @test only_fn("function<double (double, double)>") == [true]
        # Named by the function's own spelling, the declarator left on; by the
        # function that returns it; and by its own name, last.
        exprs(k) = String[r["expr"] for r in rows if r["key"] == k]
        @test "std::function<void (int)> const&" in exprs("function<void (int)>")
        @test "std::function<void (int)>" in exprs("function<void (int)>")
        @test last(exprs("function<void (int)>")) == "std::function<void (int)>"
        @test "std::function<double (double, double)>&&" in exprs("function<double (double, double)>")
        @test "std::function<int (int)>" in exprs(_SF_F)
        @test any(e -> occursin("&::twice", e), exprs(_SF_F))
        @test all(r -> "<functional>" in r["headers"], filter(r -> r["from"] == "its own name", rows))
        # A row is filed under the type, whatever position named it.
        @test all(r -> r["c_type"] == r["key"], rows)
        @test _SF_OWN.row_helpers(rows[1]) == ("end", "copy", "move", "fnmake", "fncall")
        # No `std::function` anywhere: the plan is what it was.
        plain = _SF_OWN.plan(Any[fns[end]], Dict{String,Any}(), ra; demangle = identity)
        @test isempty(plain["candidates"]) && isempty(plain["skipped"])
        # Nothing here is described from a demangled name.
        @test !any(r -> haskey(r, "inferred"), rows)

        # A function whose parameters the DWARF did not give (clang 21 and 22
        # put a lambda's class in front of them, and the parser reads none) is
        # described from its demangled name, which spells the type its own
        # way: a second key for one type, marked as the spelling no DWARF
        # signature has. The compiler says they are one type (`merged`).
        named = merge(fn("_Z6threadRKSt8functionIFiiEEi", "thread(std::function<int (int)> const&, int)", "int",
                         ["std::function<int (int)> const&", "int"]),
                      Dict{String,Any}("parameters_source" => "inferred", "return_type_source" => "dwarf"))
        rows2 = _SF_OWN.plan(vcat(fns, Any[named]), Dict{String,Any}(), ra; demangle = identity)["candidates"]
        Q = "std::function<int (int)>"
        @test sort!(unique(String[r["key"] for r in rows2])) ==
              ["function<double (double, double)>", _SF_F, "function<void (int)>", Q]
        @test all(r -> get(r, "inferred", false) == (r["key"] == Q), rows2)
        @test all(r -> r["function"] == true && r["c_type"] == r["key"], rows2)
        @test "std::function<int (int)> const&" in String[r["expr"] for r in rows2 if r["key"] == Q]
        # The same spelling in a signature the DWARF gave is no inference.
        seen = merge(named, Dict{String,Any}("parameters_source" => "dwarf"))
        @test !any(r -> haskey(r, "inferred"),
                   _SF_OWN.plan(vcat(fns, Any[seen]), Dict{String,Any}(), ra; demangle = identity)["candidates"])
    end

    @testset "the unit: its own preamble, and only where a row needs it" begin
        row(id, expr; kw...) = merge(Dict{String,Any}("id" => id, "expr" => expr, "from" => "test", "headers" => String[]),
                                     Dict{String,Any}(String(k) => v for (k, v) in kw))
        plain = _SF_OWN.unit_text(["<vector>"], Any[row(0, "std::vector<int>")])
        with = _SF_OWN.unit_text(["<vector>"], Any[row(0, "std::vector<int>"),
                                                    row(1, "std::function<int (int)> const&"; :function => true)])
        @test !occursin("fn_julia", plain) && !occursin("<functional>", plain) && !occursin("RB_OWN_FN_ROW", plain)
        @test occursin(_SF_OWN.FN_PREAMBLE, with)
        @test occursin("\nRB_OWN_ROW(0, std::vector<int>)", with)
        @test occursin("\nRB_OWN_FN_ROW(1, std::function<int (int)> const&)   // test", with)
        # Every other line of the unit is what it was.
        @test replace(with, _SF_OWN.FN_PREAMBLE * "\n" => "",
                      "RB_OWN_FN_ROW(1, std::function<int (int)> const&)   // test\n" => "") == plain
        # One row, one line.
        @test sort!(collect(values(_SF_OWN.row_of_line(with)))) == [0, 1]
        # The preamble brings no standard header for its counts or its text:
        # each would put the header's types into the library's debug info, and
        # from there into every wrapper (`memory_order`'s enumerators did).
        for h in ("<atomic>", "<memory>", "<cstdio>", "<stdexcept>", "<string>", "<mutex>")
            @test (h, occursin("#include $h", _SF_OWN.FN_PREAMBLE)) == (h, false)
        end
        @test occursin("convention $(_SF_OWN.FN_VERSION))", _SF_OWN.FN_PREAMBLE)
        @test occursin("fn_facts<n, $(_SF_OWN.FN_VERSION), ", _SF_OWN.FN_PREAMBLE)
        # Each row states the type its line named, the declarator cut.
        @test occursin("template void replibuild_force::fn_type<n, replibuild_force::fn_of<__VA_ARGS__>::type>();",
                       _SF_OWN.FN_PREAMBLE)
        @test _SF_OWN.FN_VERSION == _SF_CF.CONVENTION
    end

    @testset "the facts are read off the unit's IR" begin
        dir = mktempdir()
        ir = joinpath(dir, "own.ll")
        facts(n, size) = "define weak_odr void @_ZN16replibuild_force9own_factsILy$(n)ELy$(size)ELy8ELy7EEEvv() {"
        fnf(n, flags, codes) = "define weak_odr void @_ZN16replibuild_force8fn_factsILy$(n)ELy$(_SF_OWN.FN_VERSION)ELy$(flags)ENS_8fn_codesIJ" *
                               join(("Ly$(c)E" for c in codes)) * "EEEEEvv() {"
        helpers(n, kinds) = join(("define dso_local i32 @replibuild_own_$(k)_$(n)(ptr %0) {" for k in kinds), "\n")
        all5 = ("end", "copy", "move", "fnmake", "fncall")
        write(ir, join([
            facts(0, 32), fnf(0, 3, [516, 0, 516, 0]), helpers(0, all5),            # int(int)
            facts(1, 32), fnf(1, 3, [0, 0]), helpers(1, all5),                      # void()
            facts(2, 32), fnf(2, 1, Int[]), helpers(2, all5),                       # not a std::function, by reference only
            facts(3, 24), fnf(3, 1, Int[]), helpers(3, all5),                       # not one, and crossed by value
            facts(4, 32), fnf(4, 2, [0, 0, 2568, 1028, 1028, 0]), helpers(4, all5), # void(float&, const float&), no exceptions
            facts(5, 32), helpers(5, all5),                                         # states nothing about its call
            ], "\n") * "\n")
        @test _SF_OWN.fn_facts(ir)[0] == (version = _SF_OWN.FN_VERSION, flags = 3, codes = [516, 0, 516, 0])
        @test _SF_OWN.fn_facts(ir)[1].codes == [0, 0]
        @test !haskey(_SF_OWN.fn_facts(ir), 5)
        row(id, key; only = false) = Dict{String,Any}("id" => id, "key" => key, "c_type" => key, "from" => "t",
                                                      "expr" => key, "function" => true, "function_only" => only,
                                                      "bytes" => nothing, "ret" => false)
        plan = Dict{String,Any}("rows" => Any[row(0, "function<int (int)>"), row(1, "function<void ()>"; only = true),
                                              row(2, "function<mine>"; only = true), row(3, "function<own>"),
                                              row(4, "function<void (float &, const float &)>"; only = true),
                                              row(5, "function<silent>"; only = true)],
                                "skipped" => Any[])
        _SF_OWN.checked!(plan, ir)
        kept = Dict(r["key"] => r for r in plan["rows"])
        @test sort!(collect(keys(kept))) == ["function<int (int)>", "function<own>", "function<void ()>",
                                             "function<void (float &, const float &)>"]
        @test kept["function<int (int)>"]["fn"]["codes"] == [516, 0, 516, 0]
        @test kept["function<int (int)>"]["fn"]["throws"] == true
        @test kept["function<void (float &, const float &)>"]["fn"]["throws"] == false
        # A `function<…>` of the library's own that something crosses by value
        # keeps its three functions, and has no call.
        @test !haskey(kept["function<own>"], "fn")
        skipped = Dict(String(s["key"]) => String(s["reason"]) for s in plan["skipped"])
        @test skipped["function<mine>"] == "its line named no std::function"
        @test skipped["function<silent>"] == "its line named no std::function"

        meta = _SF_OWN.metadata(plan, Dict{String,Any}(), Dict{String,Any}())
        f = meta["types"]["function<int (int)>"]["function"]
        @test f == Dict{String,Any}("version" => _SF_OWN.FN_VERSION, "throws" => true, "ret" => [516, 0], "args" => [[516, 0]],
                                    "make_symbol" => "replibuild_own_fnmake_0", "call_symbol" => "replibuild_own_fncall_0")
        @test meta["types"]["function<void ()>"]["function"]["args"] == Vector{Int}[]
        @test meta["types"]["function<void (float &, const float &)>"]["function"]["args"] == [[2568, 1028], [1028, 0]]
        @test !haskey(meta["types"]["function<own>"], "function")
        @test meta["types"]["function<int (int)>"]["end_symbol"] == "replibuild_own_end_0"

        # A row whose two functions the unit does not define is no row.
        write(ir, join([facts(0, 32), fnf(0, 3, [516, 0, 516, 0]), helpers(0, ("end", "copy", "move"))], "\n") * "\n")
        plan = Dict{String,Any}("rows" => Any[row(0, "function<int (int)>")], "skipped" => Any[])
        _SF_OWN.checked!(plan, ir)
        @test isempty(plan["rows"]) && plan["skipped"][1]["reason"] == "the compiled unit does not define its functions"
        # ...and one the library does not export is none either.
        plan = Dict{String,Any}("rows" => Any[row(0, "function<int (int)>")], "skipped" => Any[])
        _SF_OWN.exported!(plan, Set(["replibuild_own_end_0", "replibuild_own_copy_0", "replibuild_own_move_0",
                                     "replibuild_own_fnmake_0"]))
        @test isempty(plan["rows"])
    end

    @testset "one type, one row, whatever a signature spells it" begin
        dir = mktempdir()
        ir = joinpath(dir, "own.ll")
        II = "St8functionIFiiEE"                       # std::function<int(int)>
        VI = "St8functionIFviEE"                       # std::function<void(int)>
        DI = "St8functionIFdRKN3fnl4ItemEPS1_EE"       # std::function<double(const fnl::Item&, fnl::Item*)>
        ty(n, t; quoted = false) = "define weak_odr dso_local void @" * (quoted ? "\"" : "") *
                                   "_ZN16replibuild_force7fn_typeILy$(n)E$(t)EEvv" * (quoted ? "\"" : "") * "() #0 comdat {"
        write(ir, join([ty(0, II), ty(3, VI), ty(12, DI; quoted = true), ty(26, II),
                        # Not a row's statement: a declaration, another helper, a call inside a body.
                        "declare void @_ZN16replibuild_force7fn_typeILy40E$(II)EEvv()",
                        "define weak_odr void @_ZN16replibuild_force9own_factsILy41ELy32ELy8ELy7EEEvv() {",
                        "  call void @_ZN16replibuild_force7fn_typeILy42E$(II)EEvv()"], "\n") * "\n")
        types = _SF_OWN.fn_types(ir)
        @test types == Dict(0 => II, 3 => VI, 12 => DI, 26 => II)
        @test isempty(_SF_OWN.fn_types(joinpath(dir, "absent.ll")))

        Q = "std::function<int (int)>"
        V = "function<void (int)>"
        row(id, key; inferred = false, only = false, ret = false, fnrow = true) = merge(
            Dict{String,Any}("id" => id, "key" => key, "c_type" => key, "from" => "t", "expr" => key,
                             "bytes" => nothing, "ret" => ret),
            fnrow ? Dict{String,Any}("function" => true) : Dict{String,Any}(),
            inferred ? Dict{String,Any}("inferred" => true) : Dict{String,Any}(),
            only ? Dict{String,Any}("function_only" => true) : Dict{String,Any}())
        keys_of(rows) = String[r["key"] for r in rows]

        # The key the DWARF spells is kept, in either order of the rows.
        for order in ([1, 2, 3], [3, 2, 1], [2, 3, 1])
            rows = Any[row(0, _SF_F), row(3, V; only = true), row(26, Q; inferred = true, only = true)][order]
            (kept, same) = _SF_OWN.merged(rows, types)
            @test sort!(keys_of(kept)) == [_SF_F, V]
            @test same == [Dict{String,Any}("key" => Q, "c_type" => Q, "ret" => false, "as" => _SF_F)]
            # The rows left are in the order they came in.
            @test keys_of(kept) == filter(!=(Q), keys_of(rows))
        end
        # ...even where its name sorts after the other's.
        let (kept, same) = _SF_OWN.merged(Any[row(0, "a::function<int (int)>"; inferred = true), row(26, Q)], types)
            @test keys_of(kept) == [Q] && same[1]["key"] == "a::function<int (int)>" && same[1]["as"] == Q
        end
        # Two spellings of one kind: the smallest key.
        let (kept, same) = _SF_OWN.merged(Any[row(26, Q; inferred = true), row(0, "b"; inferred = true)], types)
            @test keys_of(kept) == ["b"] && same[1]["as"] == "b"
        end
        # The row kept is more than its two functions when either key is
        # crossed by value.
        let (kept, _) = _SF_OWN.merged(Any[row(0, _SF_F; only = true), row(26, Q; inferred = true)], types)
            @test keys_of(kept) == [_SF_F] && !haskey(kept[1], "function_only")
        end
        let (kept, _) = _SF_OWN.merged(Any[row(0, _SF_F; only = true), row(26, Q; inferred = true, only = true)], types)
            @test kept[1]["function_only"] == true
        end
        # Nothing to merge: the rows as they were. A row the unit states no
        # type for, and a row that is no `function` row, are never merged.
        let rows = Any[row(0, _SF_F), row(3, V), row(12, "function<double (const fnl::Item &, fnl::Item *)>")]
            (kept, same) = _SF_OWN.merged(rows, types)
            @test kept === rows && isempty(same)
        end
        let rows = Any[row(0, _SF_F), row(7, Q; inferred = true), row(26, "vector<int>"; fnrow = false)]
            (kept, same) = _SF_OWN.merged(rows, types)
            @test kept === rows && isempty(same)
        end
        @test _SF_OWN.merged(Any[row(0, _SF_F), row(26, Q)], Dict{Int,String}()) == (Any[row(0, _SF_F), row(26, Q)], Dict{String,Any}[])

        # The metadata: the key that left has the kept row's answers and
        # functions, and says whose they are.
        facts(n) = "define weak_odr void @_ZN16replibuild_force9own_factsILy$(n)ELy32ELy8ELy7EEEvv() {"
        fnf(n) = "define weak_odr void @_ZN16replibuild_force8fn_factsILy$(n)ELy$(_SF_OWN.FN_VERSION)ELy3ENS_8fn_codesIJLy516ELy0ELy516ELy0EEEEEEvv() {"
        helpers(n) = join(("define dso_local i32 @replibuild_own_$(k)_$(n)(ptr %0) {"
                           for k in ("end", "copy", "move", "fnmake", "fncall")), "\n")
        write(ir, join([facts(0), fnf(0), helpers(0), ty(0, II)], "\n") * "\n")
        (kept, same) = _SF_OWN.merged(Any[row(0, _SF_F), row(26, Q; inferred = true, only = true)], types)
        plan = Dict{String,Any}("rows" => kept, "skipped" => Any[], "same" => same)
        _SF_OWN.checked!(plan, ir)
        meta = _SF_OWN.metadata(plan, Dict{String,Any}(), Dict{String,Any}())["types"]
        @test sort!(collect(keys(meta))) == [_SF_F, Q]
        @test !haskey(meta[_SF_F], "same_as") && meta[Q]["same_as"] == _SF_F
        @test delete!(copy(meta[Q]), "same_as") == meta[_SF_F]
        @test meta[Q]["function"]["make_symbol"] == "replibuild_own_fnmake_0"
        # A plan with no `same` (every plan before this) is what it was.
        @test _SF_OWN.metadata(Dict{String,Any}("rows" => kept, "skipped" => Any[]), Dict{String,Any}(),
                               Dict{String,Any}())["types"] == Dict{String,Any}(_SF_F => meta[_SF_F])
        # The kept row refused: no entry for it, and none for its other key.
        write(ir, join([facts(0), helpers(0)[1:0]], "\n") * "\n")
        (kept, same) = _SF_OWN.merged(Any[row(0, _SF_F; only = true), row(26, Q; inferred = true, only = true)], types)
        plan = Dict{String,Any}("rows" => kept, "skipped" => Any[], "same" => same)
        _SF_OWN.checked!(plan, ir)
        @test isempty(_SF_OWN.metadata(plan, Dict{String,Any}(), Dict{String,Any}())["types"])
    end

    @testset "what the compiler's numbers mean" begin
        c = _SF_CF.c_type
        code(kind, size) = kind * 256 + size
        @test c(code(0, 0), 0) == "Cvoid"
        @test c(code(1, 1), 0) == "Bool"
        @test [c(code(2, s), 0) for s in (1, 2, 4, 8)] == ["Int8", "Int16", "Int32", "Int64"]
        @test [c(code(3, s), 0) for s in (1, 2, 4, 8)] == ["UInt8", "UInt16", "UInt32", "UInt64"]
        @test c(code(13, 1), 0) == "Cchar"
        @test c(code(4, 4), 0) == "Cfloat" && c(code(4, 8), 0) == "Cdouble"
        # An enum is the integer of its size and sign.
        @test c(code(8, 4), 0) == "Int32" && c(code(9, 1), 0) == "UInt8"
        # A pointer or a reference: to a scalar, to `const char`, to anything else.
        @test c(code(6, 8), code(13, 1)) == "Cstring"            # const char*
        @test c(code(5, 8), code(13, 1)) == "Ptr{Cchar}"         # char*: a buffer
        @test c(code(11, 8), code(13, 1)) == "Ptr{Cchar}"        # const char&: no string
        @test c(code(10, 8), code(4, 4)) == "Ptr{Cfloat}"        # float&
        @test c(code(5, 8), code(2, 4)) == "Ptr{Int32}"
        @test c(code(5, 8), 0) == "Ptr{Cvoid}"                   # void*
        @test c(code(11, 8), code(12, 0)) == "Ptr{Cvoid}"        # const Class&
        @test c(code(7, 8), code(12, 0)) == "Ptr{Cvoid}"         # Class&&
        @test c(code(5, 8), code(15, 0)) == "Ptr{Cvoid}"         # a function pointer
        # Every spelling is a type of this host of the stated size.
        for (kind, size) in ((1, 1), (2, 1), (2, 2), (2, 4), (2, 8), (3, 4), (4, 4), (4, 8), (8, 4), (9, 2), (13, 1))
            T = Core.eval(Base, Meta.parse(c(code(kind, size), 0)))
            @test (kind, size, sizeof(T)) == (kind, size, size)
        end
        # Not carried, and each says what it is.
        for (cd, word) in ((code(12, 0), "class or union by value"), (code(4, 16), "long double"),
                           (code(2, 16), "16-byte integer"), (code(15, 0), "no C call carries"),
                           (code(5, 4), "no C call carries"))
            @test c(cd, 0) === nothing
            @test occursin(word, _SF_CF.refusal(cd, 0))
        end
    end

    @testset "a Julia error on its way through C++" begin
        id = _SF_J.keep_julia_error(_SFBoom(1))
        @test id != 0
        msg = "RepliBuild: Julia error #$(id), thrown by a Julia function C++ called"
        @test _SF_J.thrown_id(msg) == id
        @test_throws _SFBoom(1) _SF_J.throw_cxx(msg)
        # Given back once: the same message again is an exception of C++'s.
        @test_throws _SF_J.CxxException _SF_J.throw_cxx(msg)
        @test_throws _SF_J.CxxException("vector::at") _SF_J.throw_cxx("vector::at")
        @test _SF_J.thrown_id("std::bad_alloc") === nothing
        @test _SF_J.thrown_id("prefix RepliBuild: Julia error #3, thrown") === nothing
        # The text is the unit's own.
        @test occursin("\"RepliBuild: Julia error #\", id, \", thrown by a Julia function C++ called\"", _SF_OWN.FN_PREAMBLE)
        # An exception C++ swallowed never asks: the oldest are let go of.
        first_id = _SF_J.keep_julia_error(_SFBoom(2))
        for i in 1:(_SF_J._JULIA_ERRORS_KEPT + 5)
            _SF_J.keep_julia_error(_SFBoom(i))
        end
        @test length(_SF_J._JULIA_ERRORS) <= _SF_J._JULIA_ERRORS_KEPT
        @test_throws _SF_J.CxxException _SF_J.throw_cxx("RepliBuild: Julia error #$(first_id), thrown by …")
        empty!(_SF_J._JULIA_ERRORS)
    end

    @testset "the C function's body: an error never leaves it" begin
        holder(f; throws = true, collecting = false, keep = false) = _SF_CF.Holder(f, _SF_F, throws, nothing, collecting, keep)
        thrown = Ref{Culonglong}(0)
        call(h, R, args...) = GC.@preserve h thrown _SF_CF.callback(R, pointer_from_objref(h),
                                                                    Base.unsafe_convert(Ptr{Culonglong}, thrown), args...)
        h = holder(x -> 2x)
        @test call(h, Cint, Cint(21)) === Cint(42)
        @test thrown[] == 0
        # The result is converted as a C return is, and `void` has none.
        @test call(holder(x -> 2.0), Cint, Cint(1)) === Cint(2)
        @test call(holder(x -> "ignored"), Cvoid, Cint(1)) === nothing
        @test call(holder(() -> true), Bool) === true
        # An error where C++ can throw: its number, and a zero.
        h = holder(x -> throw(_SFBoom(x)))
        @test call(h, Cint, Cint(7)) === Cint(0)
        @test thrown[] != 0
        @test_throws _SFBoom(7) _SF_J.throw_cxx("RepliBuild: Julia error #$(thrown[]), thrown by a Julia function C++ called")
        thrown[] = 0
        # A result of the wrong type is an error like any other.
        @test call(holder(x -> "text"), Cint, Cint(1)) === Cint(0)
        @test thrown[] != 0
        @test_throws MethodError _SF_J.throw_cxx("RepliBuild: Julia error #$(thrown[]), thrown by a Julia function C++ called")
        thrown[] = 0
        # Where C++ cannot throw (`keep`), and for a unit compiled without
        # exceptions: kept for the call that is waiting, the first one only,
        # and the function is not called again.
        for h in (holder(x -> throw(_SFBoom(x)); collecting = true, keep = true),
                  holder(x -> throw(_SFBoom(x)); throws = false, collecting = true))
            calls = Ref(0)
            g = _SF_CF.Holder(x -> (calls[] += 1; h.f(x)), _SF_F, h.throws, nothing, true, (@atomic h.keep))
            @test call(g, Cint, Cint(3)) === Cint(0)
            @test call(g, Cint, Cint(4)) === Cint(0)
            @test thrown[] == 0
            @test calls[] == 1
            @test (@atomic g.error)[1] == _SFBoom(3)
            a = _SF_CF.FunctionArg{NTuple{16, UInt8}}(C_NULL, nothing, nothing, nothing, g)
            @test_throws _SFBoom(3) _SF_CF.checked(a, 5)
            @test _SF_CF.checked(a, 5) == 5                       # thrown once
            _SF_CF.settle!(a)
            @test !(@atomic g.collecting) && !(@atomic g.keep)
        end
        # No error kept: the call's own result.
        a = _SF_CF.FunctionArg{NTuple{16, UInt8}}(C_NULL, nothing, nothing, nothing, holder(identity; collecting = true))
        @test _SF_CF.checked(a, :result) === :result
        @test _SF_CF.checked(_SF_CF.FunctionArg{NTuple{16, UInt8}}(C_NULL, nothing, nothing, nothing, nothing), 1) == 1
        @test _SF_CF._zero(Ptr{Cfloat}) == C_NULL && _SF_CF._zero(Cstring) == Cstring(C_NULL) && _SF_CF._zero(Bool) === false
    end

    @testset "text: a std::string in the function's own call" begin
        CF = _SF_CF
        code(kind, size) = kind * 256 + size
        P = sizeof(Ptr{Cvoid})
        pre = replace(_SF_OWN.FN_PREAMBLE, r"//[^\n]*" => "")      # the C++, without its comments
        # The compiler's kind 14 is text, at a pointer's size, and nothing else is.
        @test CF.c_type(code(14, P), 0) == CF.TEXT == "RepliBuild.CxxFunctions.Text"
        @test CF.c_type(code(14, 1), 0) === nothing
        @test Core.eval(@__MODULE__, Meta.parse(CF.TEXT)) === CF.Text
        @test CF.c_type(code(12, 0), 0) === nothing                 # any other class by value
        @test CF.c_type(code(10, P), code(12, 0)) == "Ptr{Cvoid}"   # a string to write: an address
        @test occursin("enum : unsigned long long { fn_text_code = 14ull * 256ull + sizeof(void*) };", pre)
        # What the C function declares for it, and what a reader is told.
        @test CF.entry_type(CF.TEXT) == "Ptr{RepliBuild.CxxFunctions.TextView}" && CF.entry_type("Int32") == "Int32"
        @test CF.shown_type(CF.TEXT) == "String" && CF.shown_type("Cdouble") == "Cdouble"
        # The two structs are the unit's, word for word.
        @test fieldtypes(CF.TextView) == (Ptr{UInt8}, Csize_t) && sizeof(CF.TextView) == 2P
        @test fieldtypes(CF.TextSink) == (Ptr{Cvoid}, Ptr{Cvoid}) && sizeof(CF.TextSink) == 2P
        @test occursin("struct fn_str { const char* p; std::size_t n; };", pre)
        @test occursin("struct fn_sink { void* to; int (*put)(void* to, const char* p, std::size_t n); };", pre)
        # A string is known by what it has: the unit names none, and includes
        # no header for one (a row that names a string has brought its own).
        @test occursin("typename T::traits_type, typename T::allocator_type", pre)
        @test !occursin("std::string", pre) && !occursin("basic_string", pre) && !occursin("#include <string", pre)
        # By value, const& and && are text; a string the callee writes is not.
        @test occursin("!(std::is_lvalue_reference<T>::value && !std::is_const<V>::value)", pre)
        @test occursin("value = !std::is_reference<R>::value && fn_owns_text<", pre)

        holder(f; throws = true, collecting = false, keep = false) = CF.Holder(f, _SF_F, throws, nothing, collecting, keep)
        thrown = Ref{Culonglong}(0)
        kept_error() = (id = thrown[]; thrown[] = 0; "RepliBuild: Julia error #$(id), thrown by a Julia function C++ called")
        text = "héllo\0wörld"
        view = Ref(CF.TextView(pointer(text), sizeof(text)))
        none = Ref(CF.TextView(C_NULL, 0))
        vp(v) = Base.unsafe_convert(Ptr{CF.TextView}, v)

        # An argument C++ lends is a String of the Julia function's own.
        got = Any[]
        h = holder((s, n) -> (push!(got, s); n + ncodeunits(s)))
        r = GC.@preserve h thrown text view CF.callback(Cint, pointer_from_objref(h), Base.unsafe_convert(Ptr{Culonglong}, thrown),
                                                         vp(view), Cint(1))
        @test r === Cint(1 + sizeof(text))
        @test got == Any[text] && got[1] isa String && pointer(got[1]) != pointer(text)
        h = holder(s -> (push!(got, s); 0))
        GC.@preserve h thrown none CF.callback(Cint, pointer_from_objref(h), Base.unsafe_convert(Ptr{Culonglong}, thrown), vp(none))
        @test got[end] === ""
        # Anything that is not a view is passed as it came.
        @test CF._julia_arg(Cint(3)) === Cint(3) && CF._julia_arg(C_NULL) === C_NULL

        # A text result is handed to the sink while it is held, and nothing
        # is returned.
        empty!(_SF_PUT)
        to = Ptr{Cvoid}(1234)
        sink = Ref(CF.TextSink(to, @cfunction(_sf_put, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t))))
        callt(h, args...) = GC.@preserve h thrown sink text view CF.callback(
            CF.Text, pointer_from_objref(h), Base.unsafe_convert(Ptr{Culonglong}, thrown),
            Base.unsafe_convert(Ptr{CF.TextSink}, sink), args...)
        @test callt(holder(uppercase), vp(view)) === nothing
        @test callt(holder(s -> SubString(s, 1, 1)), vp(view)) === nothing      # any Julia string
        @test callt(holder(() -> ""), ) === nothing
        @test _SF_PUT == Any[(to, uppercase(text)), (to, "h"), (to, "")]
        @test thrown[] == 0
        # What is no string is the Julia function's error, and nothing is put.
        empty!(_SF_PUT)
        for bad in (42, nothing, :sym, UInt8[0x61])
            @test callt(holder(s -> bad), vp(view)) === nothing
            @test thrown[] != 0
            e = try _SF_J.throw_cxx(kept_error()); nothing catch err; err end
            @test e isa ArgumentError && occursin("a Julia string goes there", e.msg) && occursin(string(typeof(bad)), e.msg)
        end
        @test isempty(_SF_PUT)
        # C++ could not copy it: an error like any other in the function.
        _SF_PUT_RC[] = 1
        @test callt(holder(identity), vp(view)) === nothing
        _SF_PUT_RC[] = 0
        @test thrown[] != 0
        @test_throws OutOfMemoryError _SF_J.throw_cxx(kept_error())
        # An error kept where C++ cannot throw: C++ goes on with the empty
        # string it started with, and the function is not called again.
        calls = Ref(0)
        g = holder(s -> (calls[] += 1; throw(_SFBoom(9))); collecting = true, keep = true)
        @test callt(g, vp(view)) === nothing && callt(g, vp(view)) === nothing
        @test (calls[], thrown[], isempty(_SF_PUT)) == (1, 0, true)
        @test (@atomic g.error)[1] == _SFBoom(9)

        # A wrapper written before text (convention 1) is served as it was;
        # one from a convention this runtime does not know is refused.
        k = RepliBuild.CxxObjects.Kind("function<v1>", 16, 8, true, true, true, "e", "c", "m")
        @test CF.SERVED == 1:CF.CONVENTION && CF.CONVENTION == 2
        @test CF.Signature(k, 1, Cint, (Cint,), "mk", "cl", true, () -> C_NULL, "lib") isa CF.Signature
        @test_throws ErrorException CF.Signature(k, 0, Cint, (Cint,), "mk", "cl", true, () -> C_NULL, "lib")
        # A signature says `String` where it is text.
        sig = CF.Signature(k, 2, CF.Text, (CF.Text, Cint), "mk", "cl", true, () -> C_NULL, "lib")
        @test sprint(show, sig) == "C++ function<v1> called as (String, Int32) -> String"
        e = try CF._refuse_arity(sig, 1); nothing catch err; err end
        @test occursin("2 argument(s): (String, Int32); 1 were given", e.msg)
    end

    @testset "the Julia function lives until C++ counted its last copy out" begin
        _SF_CF.sweep()
        (released, safe, twice) = (_SF_CF.RELEASED[], _SF_J.SAFE_CALLS[], _SF_CF.RELEASED_TWICE[])
        last_copy_destroyed(ctx) = (unsafe_store!(Ptr{UInt}(ctx), UInt(0), 2); unsafe_store!(Ptr{UInt}(ctx), UInt(1), 3))
        (ctx, w, counted) = _sf_made()
        @test counted == [(1, 0)]
        for _ in 1:4; GC.gc(true); end
        @test _sf_held(w)                                 # C++ holds a copy: rooted
        @test _SF_CF.alive() >= 1
        @test _SF_J.SAFE_CALLS[] == safe + 1              # and thunk calls are collection-safe
        @test _SF_CF.sweep() == 0                         # nothing to let go of yet
        last_copy_destroyed(ctx)
        # The collector's run lets go of it (the finalizer that re-arms
        # itself), with no call of `sweep`; the run after collects it.
        for _ in 1:6; GC.gc(true); end
        @test !_sf_held(w)
        @test _SF_CF.RELEASED[] == released + 1
        @test _SF_J.SAFE_CALLS[] == safe
        # `sweep` does it at once, and counts a context released twice.
        (ctx, w, _) = _sf_made()
        unsafe_store!(Ptr{UInt}(ctx), UInt(2), 3)
        @test _SF_CF.sweep() == 1
        @test _SF_CF.RELEASED_TWICE[] == twice + 1
        @test _SF_J.SAFE_CALLS[] == safe
        Threads.atomic_sub!(_SF_CF.RELEASED_TWICE, 1)     # this file's own, not a library's
    end

    @testset "what is made, what passes as the object it is, what is refused" begin
        k = RepliBuild.CxxObjects.Kind(_SF_F, 16, 8, true, true, true, "e", "c", "m")
        @test_throws ErrorException _SF_CF.Signature(k, _SF_CF.CONVENTION + 1, Cint, (Cint,), "mk", "cl", true, () -> C_NULL, "lib")
        sig = _SF_CF.Signature(k, _SF_CF.CONVENTION, Cint, (Cint,), "mk", "cl", true, () -> C_NULL, "lib")
        @test sig.args == Type[Cint] && sig.ret === Cint
        @test occursin("(Int32) -> Int32", sprint(show, sig))
        @test _SF_CF._callable(sin) && _SF_CF._callable(x -> x) && _SF_CF._callable(Int) && !_SF_CF._callable(5) &&
              !_SF_CF._callable("f")
        for obj in (C_NULL, Ptr{Int}(8), Ref(1), Ref(ntuple(_ -> 0x00, 16)), ntuple(_ -> 0x00, 16), Cstring(C_NULL))
            @test (typeof(obj), _SF_CF._is_object(obj)) == (typeof(obj), true)
        end
        for fn in (sin, x -> x, Int, 5, "f", (1, 2))
            @test (fn, _SF_CF._is_object(fn)) == (fn, false)
        end
        # By reference: an untyped pointer is anything (a C function pointer is
        # one), and what is neither an object nor callable is no argument.
        P = Ptr{_SFBoom}
        T = NTuple{16, UInt8}
        for x in (C_NULL, Ptr{Int}(8), 5, "f")
            @test_throws MethodError _SF_CF.function_arg(T, sig, P, false, false, x)
        end
        # A held object of another type is not this type's object, whatever its size.
        other = RepliBuild.CxxObjects.Kind("function<void ()>", 16, 8, false, true, true, "e", "c", "m")
        other.process = RepliBuild.CxxObjects._PROCESS[]
        o = RepliBuild.CxxObjects.born!(RepliBuild.CxxObjects.slot(T, other, "unused"))
        @test_throws ArgumentError _SF_CF.function_arg(T, sig, P, false, false, o)
        @test_throws ArgumentError _SF_CF.function_arg(T, sig, P, false, false, Ref(o))
        # A pointer to the type passes as it is: nothing made, nothing ended.
        a = _SF_CF.function_arg(T, sig, P, false, false, P(64))
        @test a.ptr == Ptr{Cvoid}(64) && a.temp === nothing && a.holder === nothing
        _SF_CF.settle!(a)
    end

    @testset "a thunk call is collection-safe while C++ holds a Julia function" begin
        if Sys.iswindows()
            @test_skip "the Windows call goes through libJLCS's guard, which this file does not load"
        else
            fptr = @cfunction(_sf_target, Cvoid, (Ptr{Ptr{Cvoid}},))
            x = Ref{Cint}(11)
            slots = Ptr{Cvoid}[Base.unsafe_convert(Ptr{Cvoid}, x)]
            GC.@preserve x _SF_J._invoke_void(fptr, slots)
            @test _SF_SEEN[] == 11
            x[] = 12
            Threads.atomic_add!(_SF_J.SAFE_CALLS, 1)
            try
                GC.@preserve x _SF_J._invoke_void(fptr, slots)
            finally
                Threads.atomic_sub!(_SF_J.SAFE_CALLS, 1)
            end
            @test _SF_SEEN[] == 12
            # A scalar result and a record written through a pointer: the same
            # answers either way.
            fs = @cfunction(_sf_scalar, Cint, (Ptr{Ptr{Cvoid}},))
            fr = @cfunction(_sf_record, Cvoid, (Ptr{NTuple{2, Int64}}, Ptr{Ptr{Cvoid}}))
            plain = GC.@preserve x (_SF_J._invoke_call(fs, Cint, slots), _SF_J._invoke_call(fr, NTuple{2, Int64}, slots))
            Threads.atomic_add!(_SF_J.SAFE_CALLS, 1)
            safe = try
                GC.@preserve x (_SF_J._invoke_call(fs, Cint, slots), _SF_J._invoke_call(fr, NTuple{2, Int64}, slots))
            finally
                Threads.atomic_sub!(_SF_J.SAFE_CALLS, 1)
            end
            @test plain == (Cint(13), (12, 24)) && safe == plain
            # The same call, said to be foreign code for its length.
            ex = _SF_J._safe_ccall(:Cvoid, (:(Ptr{Ptr{Cvoid}}),), (:inner_ptrs,))
            @test ex.head === :macrocall && ex.args[1] === Symbol("@ccall") && ex.args[3] == :(gc_safe = true)
            @test ex.args[4] == :($(Expr(:$, :fptr))(inner_ptrs::Ptr{Ptr{Cvoid}})::Cvoid)
        end
    end

    @testset "the wrapper text" begin
        fn(name, mangled, ret, retj, ps; noexcept = false) = Dict{String,Any}(
            "name" => name, "mangled" => mangled, "demangled" => name,
            "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => noexcept,
            "has_object_pointer" => nothing,
            "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in ps],
            "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => retj))
        V = "function<void (int)>"
        R = "function<int (Item)>"
        fns = Any[
            fn("apply", "_Z5applySt8functionIFiiEEi", "int", "Cint", [("f", _SF_F, _SF_F), ("x", "int", "Cint")]),
            fn("apply_ref", "_Z9apply_refRKSt8functionIFiiEEi", "int", "Cint",
               [("f", "const $_SF_F&", "Ref{$_SF_F}"), ("x", "int", "Cint")]),
            fn("apply_rvalue", "_Z12apply_rvalueOSt8functionIFiiEE", "int", "Cint", [("f", "$_SF_F&&", "Ref{$_SF_F}")]),
            fn("quiet", "_Z5quietRKSt8functionIFiiEE", "int", "Cint", [("f", "const $_SF_F&", "Ref{$_SF_F}")]; noexcept = true),
            fn("each", "_Z4eachRKSt8functionIFviEEi", "int", "Cint", [("f", "const $V&", "Ref{$V}"), ("n", "int", "Cint")]),
            fn("fill", "_Z4fillRSt8functionIFiiEE", "void", "Cvoid", [("out", "$_SF_F&", "Ref{$_SF_F}")]),
            fn("peek", "_Z4peekPKSt8functionIFiiEE", "int", "Cint", [("f", "const $_SF_F*", "Ptr{Cvoid}")]),
            fn("with_record", "_Z11with_recordRKSt8functionIFi4ItemEE", "int", "Cint", [("f", "const $R&", "Ref{$R}")]),
            fn("pick", "_Z4pickSt8functionIFiiEE", "int", "Cint", [("f", _SF_F, _SF_F)]),
            fn("pick", "_Z4picki", "int", "Cint", [("x", "int", "Cint")]),
            fn("choose", "_Z6chooseRKSt8functionIFiiEE", "int", "Cint", [("f", "const $_SF_F&", "Ref{$_SF_F}")]),
            fn("choose", "_Z6choosePKv", "int", "Cint", [("p", "const void*", "Ptr{Cvoid}")]),
            fn("plain", "_Z5plaini", "int", "Cint", [("x", "int", "Cint")]; noexcept = true)]
        ra = Dict{String,Any}(_SF_F => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "scope" => "std"))
        own_entry(id; fnf = nothing) = merge(
            Dict{String,Any}("size" => 32, "align" => 8, "ends" => true, "copy" => true, "move" => true, "bitwise" => false,
                             "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id",
                             "move_symbol" => "replibuild_own_move_$id", "from" => "test"),
            fnf === nothing ? Dict{String,Any}() : Dict{String,Any}("function" => merge(
                Dict{String,Any}("version" => 1, "throws" => true, "make_symbol" => "replibuild_own_fnmake_$id",
                                 "call_symbol" => "replibuild_own_fncall_$id"), fnf)))
        own = Dict{String,Any}(
            _SF_F => own_entry(0; fnf = Dict{String,Any}("ret" => [516, 0], "args" => Any[[516, 0]])),
            V => own_entry(1; fnf = Dict{String,Any}("ret" => [0, 0], "args" => Any[[516, 0]])),
            R => own_entry(2; fnf = Dict{String,Any}("ret" => [516, 0], "args" => Any[[12 * 256, 0]])))
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "fns"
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
        gen(ownership; functions = fns) = (res = Base.invokelatest(_SF_W.generate_introspective_module_cpp, cfg, lib,
                     merge(Dict{String,Any}("functions" => deepcopy(functions), "globals" => Dict{String,Any}(),
                                            "struct_definitions" => Dict{String,Any}(), "record_abi" => deepcopy(ra)),
                           ownership === nothing ? Dict{String,Any}() :
                           Dict{String,Any}("ownership" => Dict{String,Any}("types" => deepcopy(ownership), "skipped" => Any[]))),
                     "Fns", _SF_W.create_type_registry(cfg), true);
                 res isa Tuple ? String(first(res)) : String(res))
        bodies(text, name) = String[m.match for m in eachmatch(Regex("\\nfunction $(name)\\(.*?\\n\\s*end\\n", "s"), text)]
        body(text, name) = only(bodies(text, name))

        text = gen(own)
        # By value, by `const&`, by `&&`: anything callable goes there, and the
        # body makes the object, gives the call its address, throws what the
        # Julia function kept, and ends the object whether the call returned
        # or threw.
        for (f, by_value) in ("apply" => true, "apply_ref" => false, "apply_rvalue" => false)
            b = body(text, f)
            @test (f, occursin("function $f(f::Any", b)) == (f, true)
            @test (f, occursin("_rb_f1 = RepliBuild.CxxFunctions.function_arg(NTuple{32, UInt8}, _RB_FN_0, " *
                               "Ptr{function_int_int}, $by_value, false, f)", b)) == (f, true)
            @test (f, occursin(r"try RepliBuild\.CxxFunctions\.checked\(_rb_f1, GC\.@preserve _rb_f1 RepliBuild\.JITManager\.invoke\([^\n]*_rb_f1\.ptr[^\n]*\)\) finally RepliBuild\.CxxFunctions\.settle!\(_rb_f1\) end", b)) == (f, true)
            # Nothing else converts or copies the argument.
            @test (f, occursin("byvalue", b) || occursin("pointer_arg", b)) == (f, false)
        end
        # The docstring says how the Julia function is called.
        @test occursin("- `f`: a Julia function called as `(Int32) -> Int32`, or a C++ `$_SF_F` object", text)
        # A function C++ declares `noexcept` keeps an error: the thunk's own rule.
        @test occursin("_RB_FN_0, Ptr{function_int_int}, false, true, f)", body(text, "quiet"))
        @test occursin("_rb_f1 = RepliBuild.CxxFunctions.function_arg(NTuple{32, UInt8}, _RB_FN_1, Ptr{function_void_int}, false, false, f)",
                       body(text, "each"))
        # A non-const reference is written to, and a pointer names an object:
        # no Julia function goes there.
        @test occursin("function fill(out::Ref{function_int_int})", body(text, "fill"))
        @test !occursin("CxxFunctions", body(text, "fill")) && !occursin("CxxFunctions", body(text, "peek"))
        # A signature the first cut does not carry keeps what the position took.
        @test occursin("function with_record(f::Ref{function_int_Item})", body(text, "with_record"))
        @test !occursin("CxxFunctions", body(text, "with_record"))
        # Beside an integer overload the two are two methods; where a set
        # disagrees on the position, it says what a function position takes.
        @test length(bodies(text, "pick")) == 2
        @test any(b -> occursin("function pick(f::Any)", b), bodies(text, "pick"))
        @test any(b -> occursin("function pick(x::Integer)", b), bodies(text, "pick"))
        strict = "Union{Function, Ptr{function_int_int}, RepliBuild.CxxObjects.Owned{NTuple{32, UInt8}}, " *
                 "RepliBuild.CxxObjects.Moved{NTuple{32, UInt8}}, Base.RefValue{RepliBuild.CxxObjects.Owned{NTuple{32, UInt8}}}}"
        @test _SF_W._std_function_strict("Ptr{function_int_int}", 32) == strict
        @test length(bodies(text, "choose")) == 2
        @test any(b -> occursin("function choose(f::$strict)", b), bodies(text, "choose"))
        @test any(b -> occursin("function choose(p::Any)", b), bodies(text, "choose"))

        # Per type: a plain C function that takes the holder first, its address
        # found at run time, and the constant the call sites name.
        @test occursin("function _rb_fn_entry_0(holder::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a1::Int32)::Int32\n" *
                       "    return RepliBuild.CxxFunctions.callback(Int32, holder, thrown, a1)\nend\n", text)
        @test occursin("_rb_fn_pointer_0() = @cfunction(_rb_fn_entry_0, Int32, (Ptr{Cvoid}, Ptr{Culonglong}, Int32,))", text)
        @test occursin("const _RB_FN_0 = RepliBuild.CxxFunctions.Signature(_RB_OWN_0, 1, Int32, (Int32,), " *
                       "\"replibuild_own_fnmake_0\", \"replibuild_own_fncall_0\", true, _rb_fn_pointer_0, LIBRARY_PATH)", text)
        @test occursin("function _rb_fn_entry_1(holder::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a1::Int32)::Cvoid", text)
        @test occursin("\nfunction_int_int(f) = RepliBuild.CxxFunctions.make(NTuple{32, UInt8}, _RB_FN_0, f)\n", text)
        # No closure is made a C function, anywhere in the module.
        @test !occursin(r"@cfunction\(\s*\$", text)
        # One per type the build described and the wrapper carries; none for the refused one.
        @test [m.captures[1] for m in eachmatch(r"^const (_RB_FN_\d+) ="m, text)] == ["_RB_FN_0", "_RB_FN_1"]
        @test !occursin("_rb_fn_entry_2", text)
        # Each kind the section names is defined, before it; the placeholder
        # type it names is defined before it too.
        @test [m.captures[1] for m in eachmatch(r"^const (_RB_OWN_\d+) ="m, text)] == ["_RB_OWN_0", "_RB_OWN_1"]
        @test findfirst("const _RB_OWN_0", text).start < findfirst("const _RB_FN_0", text).start
        @test findfirst("struct function_int_int <: RepliBuild.NoLayout.Record;", text).start < findfirst("function_int_int(f) =", text).start
        ex = Meta.parseall(text)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex.args)

        # What the wrapper says of a described signature it does not carry.
        plan = _SF_W._std_function_plan("const $R&", own, Dict{String,Any}(), ra)
        @test plan == "C++ `$R` is not made from a Julia function, nor called from Julia: its call takes a class or " *
                      "union by value as argument 1"
        ok = _SF_W._std_function_plan("const $_SF_F&", own, Dict{String,Any}(), ra)
        @test (ok.key, ok.ret, ok.args, ok.throws, ok.kind.id) == (_SF_F, "Int32", ["Int32"], true, 0)
        @test _SF_W._std_function_plan("int", own, Dict{String,Any}(), ra) === nothing
        @test _SF_W._std_function_plan("const function<bool ()>&", own, Dict{String,Any}(), ra) === nothing

        # One C++ type is one type in the wrapper, whichever spelling a
        # signature gave it. A function described from its demangled name
        # (clang 21 and 22: `fnl::apply_thread`) writes `std::function<int
        # (int)>`; the build files that key as the other's (`same_as`), and
        # the wrapper names what the other functions name.
        Q = "std::function<int (int)>"
        named = merge(fn("threaded", "_Z8threadedRKSt8functionIFiiEEi", "int", "Cint",
                         [("arg1", "$Q const&", "Ref{Any}"), ("arg2", "int", "Cint")]),
                      Dict{String,Any}("parameters_source" => "inferred"))
        taken = fn("taken", "_Z5takenSt8functionIFiiEE", "int", "Cint", [("arg1", Q, "Any")])
        own2 = merge(own, Dict{String,Any}(Q => merge(deepcopy(own[_SF_F]), Dict{String,Any}("same_as" => _SF_F))))
        text2 = gen(own2; functions = vcat(fns, Any[named, taken]))
        @test occursin("function threaded(arg1::Any, arg2::Integer)", body(text2, "threaded"))
        @test occursin("_rb_f1 = RepliBuild.CxxFunctions.function_arg(NTuple{32, UInt8}, _RB_FN_0, " *
                       "Ptr{function_int_int}, false, false, arg1)", body(text2, "threaded"))
        @test occursin("_RB_FN_0, Ptr{function_int_int}, true, false, arg1)", body(text2, "taken"))
        section(t) = String[m.match for m in eachmatch(r"^(?:function _rb_fn_entry_|_rb_fn_pointer_|const _RB_FN_|const _RB_OWN_)[^\n]*"m, t)]
        @test section(text2) == section(text) && length(section(text)) == 8
        @test !occursin("std_function_int_int", text2) && !occursin("`$Q`", text2)
        @test body(text2, "apply_ref") == body(text, "apply_ref")
        alias = _SF_W._std_function_plan("$Q const&", own2, Dict{String,Any}(), ra)
        @test alias == ok
        @test _SF_W._ownership_kind(Q, own2, Dict{String,Any}(), ra) == _SF_W._ownership_kind(_SF_F, own2, Dict{String,Any}(), ra)
        @test _SF_W._ownership_kind(Q, own2, Dict{String,Any}(), ra).key == _SF_F
        # Without the entry the spelling names nothing the build described.
        @test _SF_W._std_function_plan("$Q const&", own, Dict{String,Any}(), ra) === nothing
        # A refused signature spelled both ways is one refusal, under one name.
        RQ = "std::function<int (Item)>"
        own3 = merge(own2, Dict{String,Any}(RQ => merge(deepcopy(own[R]), Dict{String,Any}("same_as" => R))))
        @test _SF_W._std_function_plan("$RQ const&", own3, Dict{String,Any}(), ra) == plan
        @test _SF_W._std_function_facts("$RQ const&", own3, Dict{String,Any}(), ra)[1] == R

        # Text: a std::string in the call is lent to the C function as a
        # pointer to its characters, and a text result is handed to a sink in
        # front of the arguments. The facts say so (kind 14), whatever the
        # type is called.
        tx = [14 * 256 + sizeof(Ptr{Cvoid}), 0]
        TS, TW, TM = "function<Str (const Str &, int)>", "function<void (Str &)>", "function<void (Str &&)>"
        fnv(id, fnf) = merge(own_entry(id; fnf = fnf), Dict{String,Any}()) |>
            e -> (e["function"]["version"] = 2; e)
        own_t = merge(own, Dict{String,Any}(
            TS => fnv(5, Dict{String,Any}("ret" => tx, "args" => Any[tx, [516, 0]])),
            TW => fnv(6, Dict{String,Any}("ret" => [0, 0], "args" => Any[[10 * 256 + 8, 12 * 256]])),
            TM => fnv(7, Dict{String,Any}("ret" => [0, 0], "args" => Any[tx]))))
        fns_t = vcat(fns, Any[
            fn("decorate", "_Z8decorateRKSt8functionIF3StrRKS0_iEE", "int", "Cint", [("f", "const $TS&", "Ref{$TS}")]),
            fn("fill_text", "_Z9fill_textRKSt8functionIFvR3StrEE", "int", "Cint", [("f", "const $TW&", "Ref{$TW}")]),
            fn("consume", "_Z7consumeRKSt8functionIFvO3StrEE", "int", "Cint", [("f", "const $TM&", "Ref{$TM}")])])
        text_t = gen(own_t; functions = fns_t)
        V, K = "Ptr{RepliBuild.CxxFunctions.TextView}", "Ptr{RepliBuild.CxxFunctions.TextSink}"
        @test occursin("function _rb_fn_entry_5(holder::Ptr{Cvoid}, thrown::Ptr{Culonglong}, sink::$K, a1::$V, a2::Int32)::Cvoid\n" *
                       "    return RepliBuild.CxxFunctions.callback(RepliBuild.CxxFunctions.Text, holder, thrown, sink, a1, a2)\nend\n", text_t)
        @test occursin("_rb_fn_pointer_5() = @cfunction(_rb_fn_entry_5, Cvoid, (Ptr{Cvoid}, Ptr{Culonglong}, $K, $V, Int32,))", text_t)
        @test occursin("const _RB_FN_5 = RepliBuild.CxxFunctions.Signature(_RB_OWN_5, 2, RepliBuild.CxxFunctions.Text, " *
                       "(RepliBuild.CxxFunctions.Text, Int32), \"replibuild_own_fnmake_5\"", text_t)
        @test occursin("function _rb_fn_entry_7(holder::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a1::$V)::Cvoid\n" *
                       "    return RepliBuild.CxxFunctions.callback(Cvoid, holder, thrown, a1)\nend\n", text_t)
        # A string the callee writes is an address, as before.
        @test occursin("function _rb_fn_entry_6(holder::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a1::Ptr{Cvoid})::Cvoid", text_t)
        # A reader is told `String`.
        @test occursin("- `f`: a Julia function called as `(String, Int32) -> String`, or a C++ `$TS` object", text_t)
        @test occursin("that calls the Julia function `f` as `(String, Int32) -> String`", text_t)
        @test occursin("function decorate(f::Any)", body(text_t, "decorate"))
        @test occursin("\nfunction_Str_const_Str_int(f) = RepliBuild.CxxFunctions.make(NTuple{32, UInt8}, _RB_FN_5, f)\n", text_t)
        # One method per dispatch signature. `Str &` and `Str &&` are one name
        # in Julia: with two types behind it the name makes neither and calls
        # neither, the module says so beside each, and both still take a
        # Julia function where they are parameters.
        shared = _SF_W._std_function_shared_names(
            Dict(i => _SF_W._std_function_plan("const $t&", own_t, Dict{String,Any}(), ra) for (i, t) in enumerate((TS, TW, TM))),
            Set(["function_void_Str", "function_Str_const_Str_int"]))
        @test shared == Dict("function_void_Str" => sort([TW, TM]))
        @test !occursin("function_void_Str(f) =", text_t) && !occursin("(f::Ptr{function_void_Str})(args...)", text_t)
        @test count("# `function_void_Str` is also the name of C++ `", text_t) == 2
        @test occursin("is also the name of C++ `$TM` in this module: no `function_void_Str(f)` makes this type,", text_t)
        @test occursin("_RB_FN_6, Ptr{function_void_Str}, false, false, f)", body(text_t, "fill_text"))
        @test occursin("_RB_FN_7, Ptr{function_void_Str}, false, false, f)", body(text_t, "consume"))
        @test _SF_W._assert_no_duplicate_methods(text_t, "Fns") === nothing
        ex_t = Meta.parseall(text_t)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex_t.args)
        # What the other types had, they have.
        @test issubset(section(text), section(text_t)) && length(section(text_t)) == length(section(text)) + 12
        # A library built by a RepliBuild this one does not serve: the type
        # is named, with what to do, and its positions keep what they took.
        own_x = merge(own, Dict{String,Any}(_SF_F => (e = deepcopy(own[_SF_F]); e["function"]["version"] = 3; e)))
        refused = _SF_W._std_function_plan("const $_SF_F&", own_x, Dict{String,Any}(), ra)
        @test refused isa String && occursin("convention 3", refused) && occursin("RepliBuild.build again", refused)
        @test !occursin("_RB_FN_0", gen(own_x))

        # Metadata with no `function` facts (built before they were asked
        # for), and metadata with no `ownership` at all: the wrapper it was.
        bare = Dict{String,Any}(k => filter(p -> first(p) != "function", v) for (k, v) in own)
        for old in (gen(bare), gen(nothing))
            @test !occursin("CxxFunctions", old) && !occursin("_RB_FN_", old) && !occursin("_rb_fn_", old)
            @test occursin("function apply_ref(f::Ref{function_int_int}, x::Integer)", body(old, "apply_ref"))
            @test occursin("RepliBuild.JITManager.pointer_arg(", body(old, "apply_ref"))
            @test occursin("function apply(f::Any, x::Integer)", body(old, "apply"))
        end
        @test occursin("RepliBuild.CxxObjects.byvalue(NTuple{32, UInt8}, _RB_OWN_0, LIBRARY_PATH, f)", body(gen(bare), "apply"))
        # A function with no `std::function` in it is the same text either way.
        @test body(text, "plain") == body(gen(nothing), "plain")
    end
end
