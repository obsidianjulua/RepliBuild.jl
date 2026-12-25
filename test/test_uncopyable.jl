# =============================================================================
# A type whose copy or move does not compile keeps the rest of what the build made for it
#
#   * which function of a row the compiler's errors are in is read from the lines of the
#     unit the diagnostics lead through, never from their words (`blamed_parts`);
#   * the row loses that function, once, and is written after the others with it answering
#     "cannot be done" (`lose_parts!`, `LOST_PREAMBLE`); a unit with no such row is byte
#     for byte what it was;
#   * a row whose kind's functions do not compile is still an object to end;
#   * a container of what C++ cannot copy has no Julia value at a call and is read in
#     place, where the build says it may be (`in_place`); older metadata wraps as it did;
#   * the runtime refuses to convert one.
#
# No toolchain. The live calls are devtests' test_uncopyable_live.jl.
#
# Negative checks, each undone: `part_of_line` made to answer nothing: "whose fault an
# error is" fails; `_first_uncopied` made to answer "": "no value at a call, elements in
# place" fails.
# =============================================================================

using Test
using RepliBuild

const _UN_OU = RepliBuild.OwnershipUnit
const _UN_W = RepliBuild.Wrapper
const _UN_CC = RepliBuild.CxxContainers
const _UN_CO = RepliBuild.CxxObjects

_un_row(id, expr; kw...) = merge(Dict{String,Any}("id" => id, "key" => expr, "expr" => expr, "headers" => String[], "from" => "f",
                                                  "c_type" => expr, "ret" => true, "bytes" => nothing),
                                 Dict{String,Any}(String(k) => v for (k, v) in kw))
_un_line(text, mark) = findfirst(l -> occursin(mark, l), split(text, '\n'))

@testset "whose fault an error is" begin
    text = _UN_OU.unit_text(["<vector>"], [_un_row(4, "A"), _un_row(5, "B"), _un_row(6, "C")])
    (copy_, copy, move_, trait) = (_un_line(text, "static int copy_(std::true_type"), _un_line(text, "static int copy(void* d"),
                                   _un_line(text, "static int move_(std::true_type"), _un_line(text, "(std::is_copy_constructible<V>::value ?"))
    row(id) = _un_line(text, "RB_OWN_ROW($id, ")
    p = "/x/probe.cpp"
    note(l, words = "in instantiation of something requested here") = "$p:$l:7: note: $words"
    out = join(["/usr/include/v.h:9:1: error: no matching function", note(copy_), "/usr/include/v.h:30:2: note: candidate", note(copy), note(row(4)),
                "/usr/include/v.h:9:1: error: another", note(move_), note(row(4)),
                "$p:$(row(5)):12: error: no type named 'B'",
                "/usr/include/t.h:1:1: error: in the trait", note(trait), note(row(6)),
                "2 errors generated."], '\n')
    @test _UN_OU.blamed_parts(out, p, text) == Dict(4 => Set(["copy", "move"]), 6 => Set(["copy"]))
    # Another file's line of the same number is not the unit's.
    @test isempty(_UN_OU.blamed_parts(replace(out, "probe.cpp" => "other.cpp"), p, text))
    @test isempty(_UN_OU.blamed_parts("", p, text))
    # Each function has the lines that compile it, in both forms of a row.
    both = _UN_OU.unit_text(String[], [_un_row(1, "A"), _un_row(2, "B"; lost = ["move"])])
    n = count(==("copy"), values(_UN_OU.part_of_line(text)))
    @test n == 3 && count(==("move"), values(_UN_OU.part_of_line(text))) == 3
    @test count(==("copy"), values(_UN_OU.part_of_line(both))) > n
end

@testset "a row loses what it cannot do, once" begin
    rows = Dict{String,Any}[_un_row(1, "A"), _un_row(2, "B")]
    whole = _UN_OU.unit_text(String[], rows)
    @test !occursin("own_less", whole) && !occursin("own_lost", whole)
    @test _UN_OU.lose_parts!(rows, Dict(1 => Set(["copy"])))
    @test !_UN_OU.lose_parts!(rows, Dict(1 => Set(["copy"])))
    @test (_UN_OU.row_lost(rows[1]), _UN_OU.row_lost(rows[2])) == (["copy"], String[])
    # It still has all its functions, so nothing that finds them by name changes.
    @test _UN_OU.row_helpers(rows[1]) == ("end", "copy", "move")
    text = _UN_OU.unit_text(String[], rows)
    # The rows with everything come first, by the macro they always had.
    @test startswith(text, first(split(whole, "RB_OWN_ROW(1, ")))
    (b, undef, a) = (_un_line(text, "RB_OWN_ROW(2, B)"), _un_line(text, "#undef RB_OWN_ROW"), _un_line(text, "RB_OWN_ROW(1, A)"))
    @test b < undef < a
    @test occursin("own_lost<1> { enum : bool { copy = true, move = false }; };", text) && !occursin("own_lost<2>", text)
    @test _UN_OU.row_of_line(text) == Dict(b => 2, a => 1)
    # A symbol only its copy reaches is no reason to refuse the rest.
    reach(names) = any(startswith("replibuild_own_copy_"), names) ? "_ZN1AC1ERKS_" : nothing
    @test _UN_OU.unreached(reach, rows[1]) === nothing && _UN_OU.unreached(reach, rows[2]) !== nothing
end

@testset "rows that share the type an error is in are asked apart" begin
    # As a compiler does: an error once per file, at the first row that needs it.
    rows = Dict{String,Any}[_un_row(i, "T$i") for i in 1:40]
    bad = Set([3, 4, 20, 39])
    probe(some, _, _) = (i = findfirst(r -> r["id"] in bad, some); i === nothing ? nothing : Dict(some[i]["id"] => Set(["copy"])))
    @test _UN_OU.blamed_alone(probe, rows) == Dict(i => Set(["copy"]) for i in bad)
    @test isempty(_UN_OU.blamed_alone((_, _, _) -> nothing, rows))
end

@testset "a kind that does not compile leaves an object" begin
    for (kind, only) in _UN_OU._KIND_ONLY
        rows = Dict{String,Any}[_un_row(1, "A"; kind => true), _un_row(2, "B"; kind => true, Symbol(only) => true),
                                _un_row(3, "C"; kind => true, Symbol(only) => true, part_name = "C")]
        @test _UN_OU.demote_containers!(rows, Dict(1 => "no way", 2 => "no way", 3 => "no way"))
        @test (kind, _UN_OU.row_kind.(rows)) == (kind, [:plain, kind, :plain])
        @test rows[1]["demoted"] == "no way" && !haskey(rows[2], "demoted")
    end
end

# ── The generator ────────────────────────────────────────────────────────────

const _UN_PTR = "std::unique_ptr<ns::T, std::default_delete<ns::T> >"
_un_facts(id, size; copy = false) = Dict{String,Any}("size" => size, "align" => 8, "ends" => true, "copy" => copy, "move" => true, "bitwise" => false,
    "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id", "move_symbol" => "replibuild_own_move_$id")
_un_p(class, size, kind, type) = Dict{String,Any}("class" => class, "size" => size, "align" => 8, "kind" => kind, "type" => type)
_un_entry(id, form, type, parts...; in_place = true, copy = false) = merge(_un_facts(id, 24; copy), Dict{String,Any}(
    "version" => 2, "form" => form, "type" => type, "parts" => Any[parts...], "builds" => true, "assigns" => true, "block" => form == "range",
    "writes" => true, "finds" => form == "map", "where_symbol" => "replibuild_own_ctrwhere_$id", "make_symbol" => "replibuild_own_ctrmake_$id",
    "assign_symbol" => "replibuild_own_ctrassign_$id", "data_symbol" => "replibuild_own_ctrdata_$id", "find_symbol" => "replibuild_own_ctrfind_$id"),
    in_place ? Dict{String,Any}("in_place" => true) : Dict{String,Any}())

@testset "no value at a call, elements in place" begin
    unique_ = _un_p(5, 8, 12, _UN_PTR)
    int = Dict{String,Any}("class" => 1, "size" => 4, "align" => 4, "kind" => 2, "type" => "int")
    parts = Dict{String,Any}(_UN_PTR => _un_facts(9, 8))
    ctx(e; parts = parts) = _UN_W._ContainerContext(Dict{String,Any}("k" => e), parts, Dict{String,Any}(), Dict{String,Any}(), Dict{String,Any}(),
                                                    _ -> false, (_, _) -> nothing, Dict{Int,Any}(), Dict{Int,Any}())
    vec = _un_entry(1, "range", "std::vector<$_UN_PTR >", unique_)
    said = _UN_W._container_plan("k", ctx(vec))
    @test said isa String && occursin("which C++ cannot copy", said) && occursin("RepliBuild.elements(x)", said)
    plan = _UN_W._in_place_plan("k", ctx(vec))
    @test (plan.jtype, plan.builds) == ("Vector{RepliBuild.CxxObjects.Owned{NTuple{8, UInt8}}}", false)
    map_ = _UN_W._in_place_plan("k", ctx(_un_entry(1, "map", "std::map<int, $_UN_PTR >", int, unique_)))
    @test map_.jtype == "Dict{Int32, RepliBuild.CxxObjects.Owned{NTuple{8, UInt8}}}"
    # Nothing makes one from Julia.
    @test _UN_W._container_makers([plan, map_]) == (Any[], Dict{String,Vector{String}}())
    # A container of such containers is one too.
    inner = Dict{String,Any}(_UN_PTR => parts[_UN_PTR], "V" => vec)
    @test _UN_W._in_place_plan("k", ctx(_un_entry(2, "range", "std::vector<V>", _un_p(4, 24, 12, "V")); parts = inner)).jtype ==
          "Vector{Vector{RepliBuild.CxxObjects.Owned{NTuple{8, UInt8}}}}"
    # An optional has no elements to visit.
    opt = ctx(_un_entry(1, "optional", "std::optional<$_UN_PTR >", unique_))
    @test _UN_W._in_place_plan("k", opt) === nothing && !occursin("elements", _UN_W._container_plan("k", opt))
    # One C++ can copy is the call's plan, and no other.
    fine = ctx(_un_entry(1, "range", "std::vector<S>", _un_p(5, 8, 12, "S"); copy = true); parts = Dict{String,Any}("S" => _un_facts(9, 8; copy = true)))
    @test _UN_W._container_plan("k", fine) isa NamedTuple && _UN_W._in_place_plan("k", fine) === nothing
    # Metadata from before says nothing of reading in place.
    old = ctx(_un_entry(1, "range", "std::vector<$_UN_PTR >", unique_; in_place = false))
    @test _UN_W._container_plan("k", old) ==
          "C++ `k` takes no Julia value and is not read into one: it holds `$_UN_PTR`, which C++ cannot copy"
    @test _UN_W._in_place_plan("k", old) === nothing

    # A member: read in place, and not written.
    form(e) = _UN_W._member_form("k", merge(e, Dict{String,Any}("how" => "container")), ctx(e), Dict{String,Any}(); pointee_struct = _ -> nothing)
    @test occursin(r"^RepliBuild\.CxxMembers\.ReadOnly\(RepliBuild\.CxxMembers\.Container\{.*cannot copy its elements", form(vec)[1])
    @test form(_un_entry(1, "range", "std::vector<$_UN_PTR >", unique_; in_place = false))[1] === nothing
end

@testset "the runtime converts none" begin
    kind(name, copies) = _UN_CO.Kind(name, 8, 8, true, copies, true, "e", "c", "m")
    shape(name, form, parts...) = _UN_CC.Shape(kind(name, false), 2, form, parts, "w", "k", "a", "nolib")
    s = shape("V", :range, _UN_CC.Held(kind("U", false)))
    @test (s.uncopied, shape("W", :range, s).uncopied, shape("F", :range, _UN_CC.Held(kind("C", true))).uncopied) == ("U", "U", "")
    o = Ref((0x00, 0x00))
    e = try GC.@preserve o _UN_CC.read(Vector{_UN_CO.Owned{NTuple{8,UInt8}}}, s, Base.unsafe_convert(Ptr{Cvoid}, o)); nothing catch err; err end
    @test e isa ArgumentError && occursin("holds a `U`, which C++ cannot copy", e.msg) && occursin("RepliBuild.elements", e.msg)
end
