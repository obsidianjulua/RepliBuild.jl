# =============================================================================
# A return read through an address into an argument, live (2026-12-24)
#
# The rule of test_ref_returns.jl, on a library: ref_return_test is built and
# wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time. Its string and vector types write '#' over
# their memory when they end, so a result read after the arguments built for
# the call have ended is wrong every time, not now and then.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const RRL_DIR = joinpath(@__DIR__, "ref_return_test")
const RRL_PROBES = ["a_string_by_const_reference", "a_std_string_by_const_reference", "a_vector_by_const_reference",
                    "a_fixed_array_by_const_reference", "characters_of_an_argument",
                    "a_throw_still_ends_the_temporaries", "beside_an_out_parameter", "beside_a_julia_function",
                    "by_value_beside_temporaries", "a_map_by_const_reference",
                    "other_containers_by_const_reference", "a_view_over_an_argument", "read_from_the_bytes_returned",
                    "containers_and_views_beside_an_out_parameter", "a_kept_julia_error_before_the_read",
                    "an_argument_that_lasts", "nothing_temporary"]

# Regenerated each run: it holds absolute, machine-local paths.
function rrl_toml(aot::Bool)
    path = joinpath(RRL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "rr"
    root = "$(escape_string(RRL_DIR))"

    [compile]
    flags = ["-std=c++20", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(RRL_DIR, "src", "refs.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(RRL_DIR, "src")))"]
    aot_thunks = $(aot)

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    shim_headers = ["refs.hpp"]

    [wrap.cstring_owned]
    copy_of = "rr_give_back"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return path
end

# Every function of the wrapper that ends something it built and reads its
# return through an address: `name => whether the read comes first`.
function rrl_order(code)
    out = Dict{String,Bool}()
    for m in eachmatch(r"^function (\w+)\([^\n]*\n(.*?)^end$"ms, code)
        body = String(m.captures[2])
        fin = findfirst(" finally ", body)
        rd = nothing
        for x in eachmatch(r"\bread(?:_string|_view|_view_value|_value)?\(|unsafe_load\(|unsafe_string\(", body)
            rd = x.offset
        end
        (fin === nothing || rd === nothing) && continue
        out[String(m.captures[1])] = rd < first(fin)
    end
    return out
end

function rrl_check_probe(r)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in RRL_PROBES
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(RRL_PROBES)
end

if requires("a return read through an address into an argument, live", :libJLCS, :clangxx)
@testset "A return read through an address into an argument, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(RRL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = rrl_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    readers = ["rr_pick", "rr_pick_text", "rr_same", "rr_same_ints", "rr_front", "rr_chars_of",
               "rr_copy_of", "rr_checked", "rr_grow", "rr_visit",
               "rr_same_counts", "rr_same_std_counts", "rr_same_ids", "rr_same_names", "rr_same_entries", "rr_same_maybe",
               "rr_name_at", "rr_view_of", "rr_head", "rr_listed", "rr_texts", "rr_find", "rr_put", "rr_put_view",
               "rr_grow_view", "rr_quiet_counts", "rr_quiet_head", "rr_quiet_view"]
    for (how, aot, call) in (("through the JIT", false, "JITManager.invoke("),
                             ("through thunks compiled ahead of time", true, "invoke_aot_ptr("))
        @testset "$how" begin
            wrapper = RepliBuild.wrap(rrl_toml(aot))
            @test isfile(wrapper)
            code = read(wrapper, String)
            @test occursin(call, code)
            order = rrl_order(code)
            @test sort!(collect(keys(order))) == sort(readers)
            @test sort!([n for (n, first_read) in order if !first_read]) == String[]
            # Nothing built for the call: read after it, as before.
            for f in ("rr_table_abi_cxx11", "rr_digits", "rr_slogan", "rr_lucky")
                b = match(Regex("^function $f\\(.*?^end\$", "ms"), code)
                @test (f, b !== nothing && !occursin("GC.@preserve", b.match) && !occursin("finally", b.match)) == (f, true)
            end
            rrl_check_probe(run_isolated(`$(joinpath(RRL_DIR, "probe_refs.jl")) $wrapper`; timeout = 900))
        end
    end
end
end # requires
