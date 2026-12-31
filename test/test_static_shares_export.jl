# =============================================================================
# An exported function is described by its own definition, never by a `static`
# function of its name in another file (2026-12-30)
#
# A C function has no linkage name, so the parser keys it by its bare name, and
# two files may each define one: the exported `double half(double)` and a
# `static int half(int)`. The later DIE's types replaced the earlier's, and
# `half(3)` was called as `Cint(Cint)`. `DW_AT_external` is what tells them
# apart, and it comes after `DW_AT_type` in the DIE, so the parser asks before
# it walks (`_subprogram_linkages`). The facts read off the IR
# (`_nounwind_definitions`, `_byval_definitions`) take a name per file too when
# the library is linked from several.
#
# Synthetic dumps and IR text, no toolchain. test_static_shares_export_live.jl
# builds and calls.
# =============================================================================

using Test
using RepliBuild

const SSE_C = RepliBuild.Compiler

# One compile unit's DIEs from `functions`, at offsets of its own. A function is
# (name, return, params) with keywords for the attributes under test, written in
# clang's order: name, type, then external.
function _sse_unit(base::Int, functions)
    h(x) = string(x; base = 16)
    io = IOBuffer()
    ty = Dict("double" => base + 1, "int" => base + 2, "long" => base + 3)
    println(io, " <0><$(h(base))>: Abbrev Number: 1 (DW_TAG_compile_unit)")
    for (t, size) in (("double", 8), ("int", 4), ("long", 8))
        println(io, " <1><$(h(ty[t]))>: Abbrev Number: 2 (DW_TAG_base_type)")
        println(io, "    <$(h(ty[t]))>   DW_AT_name        : (indexed string: 0x1): $t")
        println(io, "    <$(h(ty[t]))>   DW_AT_byte_size   : $size")
    end
    off = base + 0x10
    for f in functions
        println(io, " <1><$(h(off))>: Abbrev Number: 3 (DW_TAG_subprogram)")
        a(s) = println(io, "    <$(h(off))>   $s")
        get(f, :code, true) && a("DW_AT_low_pc      : (index: 0): 0x1720")
        get(f, :linkage, nothing) === nothing || a("DW_AT_linkage_name: (indexed string: 0x3): $(f.linkage)")
        a("DW_AT_name        : (indexed string: 0x5): $(f.name)")
        f.ret === nothing || a("DW_AT_type        : <0x$(h(ty[f.ret]))>")
        get(f, :external, false) && a("DW_AT_external    : 1")
        get(f, :inline, false) && a("DW_AT_inline      : 1	(inlined)")
        get(f, :declaration, false) && a("DW_AT_declaration : 1")
        for (i, p) in enumerate(f.params)
            println(io, " <2><$(h(off + i))>: Abbrev Number: 4 (DW_TAG_formal_parameter)")
            println(io, "    <$(h(off + i))>   DW_AT_name        : (indexed string: 0x9): p$i")
            println(io, "    <$(h(off + i))>   DW_AT_type        : <0x$(h(ty[p]))>")
        end
        get(f, :vararg, false) && println(io, " <2><$(h(off + 0xe))>: Abbrev Number: 6 (DW_TAG_unspecified_parameters)")
        isempty(f.params) || println(io, " <2><$(h(off + 0xf))>: Abbrev Number: 0")
        off += 0x10
    end
    println(io, " <1><$(h(off))>: Abbrev Number: 0")
    return String(take!(io))
end

_sse_dump(units...) = join((_sse_unit(0x1000 * i, u) for (i, u) in enumerate(units)))
_sse_sig(rt, key) = haskey(rt, key) ? (rt[key]["c_type"], String[p["c_type"] for p in rt[key]["parameters"]]) : nothing

function _sse_parse(dump)
    logs = Test.TestLogger(min_level = Base.CoreLogging.Warn)
    rt = Base.CoreLogging.with_logger(() -> SSE_C.parse_dwarf_dump(dump)[1], logs)
    # The arity check must not compare one function with another's DIE.
    return rt, any(r -> occursin("dropped parameters", string(r.message)), logs.logs)
end

const _SSE_PERMUTATIONS = ([1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1])

@testset "A static function lends its signature to no exported one" begin
    exported = (name = "half", ret = "double", params = ["double"], external = true)
    static = (name = "half", ret = "int", params = ["int"])

    @testset "two files, both orders" begin
        for units in (([exported], [static]), ([static], [exported]))
            rt, warned = _sse_parse(_sse_dump(units...))
            @test _sse_sig(rt, "half") == ("double", ["double"])
            @test !warned
        end
    end

    @testset "three files, two different statics, every order" begin
        ex = (name = "scale", ret = "double", params = ["double", "int", "double"], external = true)
        units = ([ex], [(name = "scale", ret = "int", params = ["int"])],
                 [(name = "scale", ret = "long", params = ["long", "long", "long", "long"])])
        for p in _SSE_PERMUTATIONS
            rt, warned = _sse_parse(_sse_dump(units[p]...))
            @test (p, _sse_sig(rt, "scale")) == (p, ("double", ["double", "int", "double"]))
            @test !warned
        end
    end

    @testset "a function that returns nothing, or takes nothing, or is variadic" begin
        # A void function has no DW_AT_type: its entry is made only when there
        # is none, so a static's stood for it in either order.
        for (ex, st) in (((name = "f", ret = nothing, params = ["double"], external = true),
                          (name = "f", ret = "int", params = ["int", "int"])),
                         ((name = "f", ret = "int", params = String[], external = true),
                          (name = "f", ret = "double", params = ["double"])),
                         ((name = "f", ret = "int", params = ["int"], external = true),
                          (name = "f", ret = nothing, params = ["int"], vararg = true)))
            for units in (([ex], [st]), ([st], [ex]))
                rt, warned = _sse_parse(_sse_dump(units...))
                @test _sse_sig(rt, "f") == (something(ex.ret, "void"), ex.params)
                @test get(rt["f"], "is_vararg", false) == false
                @test !warned
            end
        end
    end

    @testset "a static alone, and an inlined one" begin
        # No entry: an exported symbol of the name that no DIE describes
        # (another file built without -g, an alias) is refused, not guessed.
        rt, _ = _sse_parse(_sse_dump([static, (name = "other", ret = "int", params = ["int"], external = true)]))
        @test !haskey(rt, "half") && _sse_sig(rt, "other") == ("int", ["int"])
        inlined = (name = "half", ret = "int", params = ["int"], inline = true, code = false)
        for units in (([exported], [inlined]), ([inlined], [exported]))
            @test _sse_sig(_sse_parse(_sse_dump(units...))[1], "half") == ("double", ["double"])
        end
        # Another file's declaration of the exported one is external.
        rt, _ = _sse_parse(_sse_dump([static], [exported], [(name = "half", ret = "double", params = ["double"],
                                                            external = true, code = false)]))
        @test _sse_sig(rt, "half") == ("double", ["double"])
    end

    @testset "C++: a symbol names one function, but for C linkage" begin
        cxx(l; kw...) = (name = "half", linkage = l, params = ["double"], kw...)
        units = ([cxx("_Z4halfd"; ret = "double", external = true)], [cxx("_ZL4halfd"; ret = "int")],
                 [cxx("_ZN12_GLOBAL__N_14halfEd"; ret = "long")])
        for p in _SSE_PERMUTATIONS
            @test _sse_sig(_sse_parse(_sse_dump(units[p]...))[1], "_Z4halfd") == ("double", ["double"])
        end
        # `extern "C" double half(double)` has the bare key; clang mangles a
        # static in an `extern "C"` block, and a C file's static does not.
        # An asm label is a linkage name that is no mangled one.
        # A member of a type local to a function has its bare name, a
        # declaration and neither a linkage name nor `DW_AT_external`.
        for st in (cxx("_ZL4halfd"; ret = "int"), static, (static..., declaration = true, code = false), (name = "impl", linkage = "half", ret = "int", params = ["int"]))
            for units in (([exported], [st]), ([st], [exported]))
                @test _sse_sig(_sse_parse(_sse_dump(units...))[1], "half") == ("double", ["double"])
            end
        end
    end

    @testset "what is nested in a static function is still read" begin
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
         <1><20>: Abbrev Number: 2 (DW_TAG_base_type)
            <21>   DW_AT_name        : (indexed string: 0x1): int
            <22>   DW_AT_byte_size   : 4
         <1><30>: Abbrev Number: 3 (DW_TAG_subprogram)
            <31>   DW_AT_name        : (indexed string: 0x5): outer
            <32>   DW_AT_type        : <0x20>
         <2><40>: Abbrev Number: 5 (DW_TAG_structure_type)
            <41>   DW_AT_name        : (indexed string: 0x6): Local
            <42>   DW_AT_byte_size   : 4
         <3><50>: Abbrev Number: 3 (DW_TAG_subprogram)
            <51>   DW_AT_linkage_name: (indexed string: 0x7): _ZZL5outeriEN5Local3getEv
            <52>   DW_AT_name        : (indexed string: 0x8): get
            <53>   DW_AT_type        : <0x20>
            <54>   DW_AT_declaration : 1
            <55>   DW_AT_external    : 1
         <3><58>: Abbrev Number: 0
         <2><60>: Abbrev Number: 4 (DW_TAG_formal_parameter)
            <61>   DW_AT_name        : (indexed string: 0x9): x
            <62>   DW_AT_type        : <0x20>
         <2><70>: Abbrev Number: 0
         <1><71>: Abbrev Number: 0
        """
        rt, _ = _sse_parse(dump)
        @test collect(keys(rt)) == ["_ZZL5outeriEN5Local3getEv"]
    end

    @testset "a library whose functions are all static was read" begin
        # The empty-parse guard: before, such a parse was not empty, and the
        # wrap surface guard judged the library. It still does.
        dump = _sse_dump([static]) * "\n"^5000
        @test sizeof(dump) > 4096
        for ok in (true, false)
            @test SSE_C._empty_parse_verdict(dump, sizeof(dump); no_functions_ok = ok) === :ok
        end
        # Lines instead of text, as `LibDW.DumpLines` gives them.
        l = SSE_C._subprogram_linkages(split(dump, '\n'))
        @test length(l.file_local) == 1 && isempty(l.linkage_by_offset)
    end

    @testset "the IR's facts, when the library is linked from several files" begin
        mktempdir() do dir
            ex, st = joinpath(dir, "a.ll"), joinpath(dir, "b.ll")
            write(ex, """
            define dso_local void @take(ptr noundef byval(%struct.R) align 8 %0) #0 {
            define dso_local void @"q uote"(i32 %0) #0 {
            attributes #0 = { noinline }
            """)
            write(st, """
            define internal void @take(ptr noundef byval(%struct.R) align 16 %0) #0 {
            define internal void @"q uote"(i32 %0) #0 {
            define internal void @alone(ptr noundef byval(%struct.R) align 16 %0) #0 {
            attributes #0 = { nounwind }
            """)
            for files in ([ex, st], [st, ex])
                @test SSE_C._nounwind_definitions(files) == Set(["alone"])
                b = SSE_C._byval_definitions(files)
                @test [r["align"] for r in b["take"]] == [8]
                @test [r["align"] for r in b["alone"]] == [16]
            end
            # One module: every name is one function's, and is answered.
            @test SSE_C._nounwind_definitions([st]) == Set(["take", "q uote", "alone"])
        end
    end
end
