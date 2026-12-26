# =============================================================================
# A container whose elements have no address, live (2026-12-25)
#
# The rules of test_value_elements.jl, on a library: value_elements_test is built and
# wrapped, and called from Julia in a child, through the JIT and through thunks compiled
# ahead of time. Its functions write down what they received:
#
#   * `std::vector<bool>` by value, `const&`, `&&`, by a reference the function writes,
#     returned, as a member, inside a vector, a map and an optional; sizes on both sides
#     of a word, with a pattern a shifted or reversed bit changes;
#   * the library's own: a bit set given through stand-ins that point into it, and a set of
#     small numbers; and what only looks like one: a range of references (it stays what it
#     was), one that computes its values, one that does not keep what it is given;
#   * the overload table, by a library built without the question and without
#     `_taken_before_lists`, and by this one: every
#     call that answers now and did not is one that raised an error or read the object as another type, and no other moved.
#
# Needs clang++ and libJLCS.
#
# Negative checks (2026-12-25), each undone:
#   * `ask_values!` made to answer `false` is the table's other side, built on every run:
#     no function takes or gives a Julia vector for one;
#   * `val<T>::holds` made to answer `true`: "the_librarys_own" fails (a Latch of a negative
#     number is passed);
#   * `_taken_before_lists` made to answer `false`: the table's `o_list` and `o_span` rows
#     stay errors.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VEL_DIR = joinpath(@__DIR__, "value_elements_test")
const VEL_PROBES = ["returned", "given", "written", "inside_others", "members", "in_place", "one_that_lasts", "the_librarys_own",
                    "look_alikes", "many_times"]

# Regenerated each run: it holds absolute, machine-local paths.
function vel_toml(dir, aot::Bool)
    path = joinpath(dir, "replibuild.toml")
    write(path, """
    [project]
    name = "ve"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++20", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(dir, "src", "values.cpp")))"]
    aot_thunks = $(aot)

    [link]
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return path
end

function vel_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end
vel_table(output) = Dict(String(m.captures[1]) => String(strip(m.captures[2])) for m in eachmatch(r"^CALL (.*?): (.*)$"m, output))

if requires("containers of values, live", :libJLCS, :clangxx)
@testset "A container whose elements have no address, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(VEL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = vel_toml(VEL_DIR, false)
    wrapper = redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
        RepliBuild.wrap(toml_path)
    end
    @test isfile(wrapper)
    code = read(wrapper, String)
    probe = joinpath(VEL_DIR, "probe_values.jl")

    @testset "what the compiler said, and what became of it" begin
        meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
        own = meta["ownership"]
        all_of = vcat(collect(values(own["containers"])), collect(values(own["parts"])))
        by_values = sort!(unique(String[e["type"] for e in all_of if get(e, "version", 0) == RepliBuild.OwnershipUnit.VALUES_VERSION]))
        @test by_values == ["std::vector<bool, std::allocator<bool> >", "ve::BitSet", "ve::Latch", "ve::Members"]
        # References stay on the path they had, with the number they had.
        plain = only(e for e in all_of if get(e, "type", nothing) == "ve::Plain")
        @test plain["version"] == RepliBuild.OwnershipUnit.CONTAINER_VERSION && only(plain["parts"])["class"] == RepliBuild.OwnershipUnit.PART_PLAIN
        @test "Countdown" in [n["key"] for n in own["not_containers"]]
        # The size is the library's, not a table's.
        @test only(unique(Int[e["size"] for e in all_of if occursin("std::vector<bool", String(something(get(e, "type", nothing), ""))) &&
                              e["version"] == 3])) == 40
        @test !any(f -> occursin("replibuild_own_", String(get(f, "mangled", ""))) || occursin("replibuild_force", String(get(f, "mangled", ""))),
                   meta["functions"])
        for f in ("ve_make_held", "ve_kept_ptr", "ve_flip_and_count_held")
            @test occursin("\nfunction $f(", code)
        end
        @test !occursin("CppVector{Bool}", code)
    end

    @testset "called from Julia, through the JIT" begin
        vel_check_probe(run_isolated(`$probe $wrapper jit`; timeout = 900), VEL_PROBES)
    end

    @testset "the overload table, without the question and with it" begin
        dir = mktempdir()
        cp(joinpath(VEL_DIR, "src"), joinpath(dir, "src"))
        # The same library, built by a RepliBuild that does not ask.
        script = joinpath(dir, "build.jl")
        write(script, """
        using RepliBuild
        RepliBuild.OwnershipUnit.eval(:(ask_values!(probe, rows::Vector{Dict{String,Any}}, ir_path::AbstractString)::Bool = false))
        RepliBuild.Wrapper.eval(:(_taken_before_lists(plan)::Bool = false))
        RepliBuild.build(ARGS[1])
        RepliBuild.wrap(ARGS[1])
        """)
        b = run_isolated(`$script $(vel_toml(dir, false))`; timeout = 900)
        @test b.ok
        old = joinpath(dir, "julia", basename(wrapper))
        @test isfile(old)
        (before, after) = (vel_table(run_isolated(`$probe $w table`; timeout = 900).output) for w in (old, wrapper))
        @test length(after) >= 240 && keys(before) == keys(after)
        # The address of the library's own was an untyped pointer, and beside a string or
        # another vector it went to that function, which read bits as its own object.
        misread = ["o_char kept_ptr", "o_num kept_ptr", "o_uchar kept_ptr"]
        @test [(k, first(before[k]) in ('2', '3', 'e'), after[k]) for k in misread] == [(k, true, "1 flags:110") for k in misread]
        # No other call that was made before is another now.
        moved = sort!([k for k in setdiff(keys(after), misread) if get(before, k, "") != after[k]])
        @test [k => before[k] for k in moved if before[k] != "error"] == []
        @test length(moved) >= 80
        is(f, a) = after["$f $a"]
        for v in ("Vector{Bool}", "BitVector"), f in ("o_int", "o_char", "o_uchar", "o_list", "o_span", "o_num")
            @test (f, v, is(f, v), before["$f $v"]) == (f, v, "1 flags:101", "error")
        end
        @test (is("o_int", "Vector{Int32}"), is("o_char", "Vector{Cchar}"), is("o_uchar", "Vector{UInt8}")) == ("2 ints:2", "2 chars:2", "2 uchars:2")
        @test (is("o_ptr", "Vector{Bool}"), is("o_list", "a tuple"), is("o_num", "Int"), is("o_num", "String")) ==
              ("2 pointer:1", "2 list:10", "2 int:5", "3 string:text")
        @test is("o_twin", "BitVector") == "2 written:101"
        # The same choice beside a `std::vector` of anything else (`_taken_before_lists`):
        # one of a class took no vector beside a list, whatever that list holds, and
        # nothing else is moved. One of strings or of vectors is an array, and always took it.
        @test count(startswith("p_"), keys(after)) == 60
        @test filter(startswith("p_"), moved) == sort!(["$f $a" for f in ("p_objlist", "p_mixed") for a in ("Any[]", "Ref(vector)", "Vector{Any}", "a vector")])
        for f in ("p_objlist", "p_objspan", "p_mixed")
            @test (f, is(f, "a vector")) == (f, "1 vector:o1,o2,")
            @test (f, [is(f, a) for a in ("held", "Ref(held)", "typed pointer", "untyped pointer")]) == (f, fill("1 vector:k0,k1,", 4))
        end
        @test (is("p_words", "a vector"), is("p_rows", "a vector")) == ("1 vector:a,b,", "1 vector:[1 2 ],[3 ],")
        @test (is("p_objlist", "a tuple"), is("p_words", "a tuple"), is("p_mixed", "ints in a tuple")) == ("2 list:o1,o2,", "2 list:a,b,", "2 list:4,5,")
        # Two containers of one element: neither is a Julia vector's more than the other.
        @test all(k -> !startswith(k, "o_deque"), moved)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = redirect_stdout(() -> RepliBuild.wrap(vel_toml(VEL_DIR, true)), devnull)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        vel_check_probe(run_isolated(`$probe $aot_wrapper aot`; timeout = 900), vcat(["aot_thunks_resolved"], VEL_PROBES))
    end
end
end # requires
