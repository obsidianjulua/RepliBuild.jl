# =============================================================================
# std::function, live (2026-12-02)
#
# The rules of test_std_function.jl, on a library: std_function_test is built
# and wrapped, and its wrapper is called from Julia in a child.
#
#   * a Julia function goes where C++ takes a `std::function` by value, by
#     `const&` and by `&&`: a named function, a closure, a callable object;
#   * the library keeps a copy and calls it later, from another function and
#     from threads of its own, while the Julia thread that called waits in C++
#     and after the call returned. The Julia function lives as long as any C++
#     copy does, is released once when the last is destroyed (on whichever
#     thread), and is collectable afterwards;
#   * a Julia error in it becomes a C++ exception that C++ unwinds for, and
#     comes back as the error it was; where C++ cannot throw (`noexcept`, a
#     thread Julia did not start) it is kept and thrown when the call returns,
#     or printed when no call is left to throw it;
#   * a signature the wrapper does not carry is refused by name;
#   * a `std::function` the library returns by value is held where C++ built
#     it and ended once; that one, and one behind a pointer, are called from
#     Julia, and an empty one is an exception, not the end of the process.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SFL_DIR = joinpath(@__DIR__, "std_function_test")

if requires("std::function, live", :libJLCS, :clangxx)
@testset "std::function, live" begin
    toml_path = joinpath(SFL_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "fnl"
    root = "$(escape_string(SFL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(SFL_DIR, "src", "fn.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "0"
    libraries = ["pthread"]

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
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    code = read(wrapper, String)
    body(f) = [String(m.match) for m in eachmatch(Regex("\\nfunction $f\\(.*?\\nend", "s"), code)]
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own_types = meta["ownership"]["types"]
    # No C++ runtime's answer is written below: a std::function's size, and the
    # name its type has in the DWARF (libc++'s std::string is not libstdc++'s),
    # are read off what the build recorded.
    fn_types = Dict(k => v["function"] for (k, v) in own_types if haskey(v, "function"))
    key_of(sig) = only(k for k in keys(own_types) if startswith(k, "function<$sig"))

    @testset "the build described each type's call" begin
        # Every std::function the library names, in any position, has a row:
        # twelve signatures, one of them (`int(int)`) by value, by reference,
        # behind a pointer and returned.
        @test length(fn_types) == 12
        for (sig, ret, args) in (("int (int)>", "Int32", ["Int32"]), ("void ()>", "Cvoid", String[]),
                                 ("void (int)>", "Cvoid", ["Int32"]), ("double (double, double)>", "Cdouble", ["Cdouble", "Cdouble"]),
                                 ("bool (int)>", "Bool", ["Int32"]),
                                 ("unsigned long (const char *)>", string(Culong), ["Cstring"]),
                                 ("void (float &, const float &)>", "Cvoid", ["Ptr{Cfloat}", "Cfloat"]),
                                 ("fnl::Mode (fnl::Mode)>", "UInt8", ["UInt8"]),
                                 ("double (const fnl::Item &, fnl::Item *)>", "Cdouble", ["Ptr{Cvoid}", "Ptr{Cvoid}"]))
            f = fn_types[key_of(sig)]
            c(x) = RepliBuild.CxxFunctions.c_type(Int(x[1]), Int(x[2]))
            @test (sig, c(f["ret"]), String[c(a) for a in f["args"]]) == (sig, ret, args)
            @test (sig, f["throws"], f["version"]) == (sig, true, RepliBuild.CxxFunctions.CONVENTION)
        end
        # The library exports each row's five functions, and the wrapper
        # offers none of them, nor any helper of the unit, as a function.
        exported = RepliBuild.Compiler._runtime_defined_names(joinpath(dirname(wrapper), "libfnl." * Base.Libc.Libdl.dlext))
        for (k, v) in own_types
            haskey(v, "function") || continue
            for s in (v["end_symbol"], v["copy_symbol"], v["move_symbol"], v["function"]["make_symbol"], v["function"]["call_symbol"])
                @test (k, s, s in exported) == (k, s, true)
            end
        end
        @test !any(f -> occursin("replibuild", String(f["mangled"])), meta["functions"])
        @test !occursin("replibuild_force", code)
        # The unit brought no type of its own into the module.
        @test !any(k -> occursin("fn_julia", k) || occursin("fn_ctx", k) || occursin("julia_error", k),
                   keys(meta["struct_definitions"]))
    end

    @testset "the wrapper" begin
        n = own_types[key_of("int (int)>")]["size"]
        # By value, by const&, by &&: the body makes the object and settles it.
        for (f, by_value) in ("fnl_apply_value" => true, "fnl_apply_ref" => false, "fnl_apply_rvalue" => false)
            b = only(body(f))
            @test (f, occursin("function $f(f::Any, x::Integer)", b)) == (f, true)
            @test (f, occursin(Regex("_rb_f1 = RepliBuild\\.CxxFunctions\\.function_arg\\(NTuple\\{$n, UInt8\\}, _RB_FN_\\d+, " *
                                     "Ptr\\{function_int_int\\}, $by_value, false, f\\)"), b)) == (f, true)
            @test (f, occursin("RepliBuild.CxxFunctions.checked(_rb_f1, GC.@preserve _rb_f1 ", b)) == (f, true)
            @test (f, occursin("finally RepliBuild.CxxFunctions.settle!(_rb_f1) end", b)) == (f, true)
        end
        # `noexcept` in C++: the error is kept (the fifth argument).
        @test occursin(r"function_arg\(NTuple\{\d+, UInt8\}, _RB_FN_\d+, Ptr\{function_int_int\}, false, true, f\)",
                       only(body("fnl_apply_noexcept")))
        # A signature not carried keeps what the position took, and the reason
        # is the wrap's to say; one overload set, two methods.
        @test occursin("function fnl_with_record(f::Ref{function_int_fnl_Item})", only(body("fnl_with_record")))
        @test !occursin("CxxFunctions", only(body("fnl_with_record"))) && !occursin("CxxFunctions", only(body("fnl_with_long_double")))
        @test length(body("fnl_pick")) == 2 && length(body("fnl_choose")) == 2
        @test any(b -> occursin("function fnl_choose(f::Union{Function, Ptr{function_int_int}, ", b), body("fnl_choose"))
        # One plain C function per carried signature, its address found at
        # run time; no closure is made a C function.
        entries = [m.captures[1] for m in eachmatch(r"^function (_rb_fn_entry_\d+)\(holder::Ptr\{Cvoid\}, thrown::Ptr\{Culonglong\}"m, code)]
        @test length(entries) == 10 && allunique(entries)
        @test count(r"^_rb_fn_pointer_\d+\(\) = @cfunction\(_rb_fn_entry_\d+, "m, code) == 10
        @test count(r"^const _RB_FN_\d+ = RepliBuild\.CxxFunctions\.Signature\("m, code) == 10
        @test !occursin(r"@cfunction\(\s*\$", code)
        # Returned by value: built in storage the wrapper holds, never copied
        # out; behind a pointer: the typed pointer, which is callable.
        for f in ("fnl_adder", "fnl_empty", "fnl_kept_copy", "fnl_thrower")
            b = only(body(f))
            @test (f, occursin(Regex("_rb_ret = RepliBuild\\.CxxObjects\\.slot\\(NTuple\\{$n, UInt8\\}, _RB_OWN_\\d+, LIBRARY_PATH\\)"), b)) == (f, true)
            @test (f, occursin("_thunk_inplace\", RepliBuild.JITManager.slot_address(_rb_ret)", b)) == (f, true)
            @test (f, occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", b)) == (f, true)
            @test (f, occursin("slot_value", b) || occursin("Base.error", b)) == (f, false)
        end
        @test occursin("_thunk\", Ptr{function_int_int})", only(body("fnl_twice")))
        @test count(r"^\(f::Ptr\{function_\w+\}\)\(args\.\.\.\) = RepliBuild\.CxxFunctions\.call\(_RB_FN_\d+, "m, code) == 10
    end

    @testset "a Julia function, called from Julia" begin
        r = run_isolated(`$(joinpath(SFL_DIR, "probe_functions.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["called_during_the_call", "signatures", "what_is_not_a_function_is_refused", "kept_and_called_later",
                 "alive_while_cpp_holds_it_then_collectable", "a_made_function_is_an_object",
                 "called_back_into_the_library", "an_error_becomes_a_cpp_exception_and_comes_back",
                 "an_error_where_cpp_cannot_throw_is_kept", "called_from_another_thread_while_the_caller_waits",
                 "called_from_a_thread_after_the_call_returned", "an_error_nobody_waits_for_is_printed",
                 "overloads", "signatures_not_carried_say_why", "nothing_left"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
        # The error no Julia call was waiting for: printed, with the error.
        @test occursin("threw, and no Julia call is waiting that could throw the error", r.output)
        @test occursin("Boom(4242)", r.output)
    end

    @testset "a std::function Julia holds, and calls" begin
        r = run_isolated(`$(joinpath(SFL_DIR, "probe_calls.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["returned_by_value_is_held", "ended_when_julia_collects_it", "an_empty_one_is_a_julia_exception",
                 "a_cpp_exception_in_it_is_a_julia_exception", "the_librarys_own_behind_a_pointer",
                 "a_julia_function_cpp_holds_called_from_julia", "arguments_are_checked",
                 "made_from_julia_then_called_from_julia", "nothing_left"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
