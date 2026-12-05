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
#   * one C++ type is one row and one type of the wrapper, whichever way a
#     signature spells it: clang 21 and 22 leave `fnl::apply_thread` described
#     from its demangled name (`std::function<int (int)>` beside the DWARF's
#     `function<int (int)>`), and the same is done here on every compiler;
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
    # A type has one row, under the key the DWARF spells; a key that is the
    # same type spelled another way has that row's answers and says so
    # (`same_as`). Which functions are described from a demangled name is the
    # compiler's DWARF, so no count below is of spellings.
    fn_types = Dict(k => v["function"] for (k, v) in own_types if haskey(v, "function") && !haskey(v, "same_as"))
    key_of(sig) = only(k for k in keys(fn_types) if startswith(k, "function<$sig"))
    c_of(x) = RepliBuild.CxxFunctions.c_type(Int(x[1]), Int(x[2]))
    # The types whose call the wrapper carries: every code has a C type.
    carried = sort!(String[k for (k, f) in fn_types if c_of(f["ret"]) !== nothing && all(a -> c_of(a) !== nothing, f["args"])])

    @testset "the build described each type's call" begin
        # Every std::function the library names, in any position, has a row:
        # sixteen signatures, one of them (`int(int)`) by value, by reference,
        # behind a pointer and returned. Two are not carried (a class by
        # value, `long double`).
        # A count that fails prints the keys it counted.
        described = sort!(collect(String, keys(fn_types)))
        @test (described, length(described)) == (described, 16)
        @test (carried, length(carried)) == (carried, 14)
        # One row per type: no two keys have the same call, and a second
        # spelling of a type (which only some compilers' DWARF leads to) has
        # the first one's row.
        @test allunique(String[f["make_symbol"] for f in values(fn_types)])
        for (k, v) in own_types
            haskey(v, "same_as") || continue
            @test (k, haskey(fn_types, v["same_as"])) == (k, true)
            @test (k, v["function"]) == (k, fn_types[v["same_as"]])
            @test (k, v["end_symbol"]) == (k, own_types[v["same_as"]]["end_symbol"])
        end
        for (sig, ret, args) in (("int (int)>", "Int32", ["Int32"]), ("void ()>", "Cvoid", String[]),
                                 ("void (int)>", "Cvoid", ["Int32"]), ("double (double, double)>", "Cdouble", ["Cdouble", "Cdouble"]),
                                 ("bool (int)>", "Bool", ["Int32"]),
                                 ("unsigned long (const char *)>", string(Culong), ["Cstring"]),
                                 ("void (float &, const float &)>", "Cvoid", ["Ptr{Cfloat}", "Cfloat"]),
                                 ("fnl::Mode (fnl::Mode)>", "UInt8", ["UInt8"]),
                                 ("double (const fnl::Item &, fnl::Item *)>", "Cdouble", ["Ptr{Cvoid}", "Ptr{Cvoid}"]))
            f = fn_types[key_of(sig)]
            @test (sig, c_of(f["ret"]), String[c_of(a) for a in f["args"]]) == (sig, ret, args)
            @test (sig, f["throws"], f["version"]) == (sig, true, RepliBuild.CxxFunctions.CONVENTION)
        end
        # Text: a std::string in the call, by value, const& or &&, and one
        # returned, is the compiler's kind 14 and `CxxFunctions.Text` here. A
        # type is found by what the compiler said of it: its name in the
        # DWARF is the C++ runtime's own.
        T = RepliBuild.CxxFunctions.TEXT
        shape(f) = (c_of(f["ret"]), String[something(c_of(a), "none") for a in f["args"]])
        shapes = sort!([shape(f) for f in values(fn_types) if T in shape(f)[2] || shape(f)[1] == T])
        @test shapes == sort!([("Int32", [T]), (T, [T]), (T, [T, "Int32"]), ("Cvoid", [T])])
        # A string the function is to write is an address, and so is one
        # returned by reference: neither is text.
        @test count(f -> shape(f) == ("Cvoid", ["Ptr{Cvoid}"]), values(fn_types)) == 1
        @test all(f -> f["version"] == RepliBuild.CxxFunctions.CONVENTION, values(fn_types))
        # The library exports each row's five functions, and the wrapper
        # offers none of them, nor any helper of the unit, as a function.
        exported = RepliBuild.Compiler._runtime_defined_names(joinpath(dirname(wrapper), "libfnl." * Base.Libc.Libdl.dlext))
        for (k, v) in own_types
            haskey(v, "function") || continue
            for s in (v["end_symbol"], v["copy_symbol"], v["move_symbol"], v["function"]["make_symbol"], v["function"]["call_symbol"])
                @test (k, s, s in exported) == (k, s, true)
            end
        end
        # ...and no sixth row's: the unit asked about each type once.
        made = sort!(String[n for n in exported if startswith(n, "replibuild_own_fnmake_")])
        @test (made, length(made)) == (made, length(fn_types))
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
        # One of each per type the wrapper carries, which the metadata lists
        # (`carried`): a count that fails prints what was found.
        entries = [m.captures[1] for m in eachmatch(r"^function (_rb_fn_entry_\d+)\(holder::Ptr\{Cvoid\}, thrown::Ptr\{Culonglong\}"m, code)]
        @test allunique(entries)
        @test (entries, length(entries)) == (entries, length(carried))
        pointers = [m.captures[1] for m in eachmatch(r"^_rb_fn_pointer_(\d+)\(\) = @cfunction\(_rb_fn_entry_\d+, "m, code)]
        @test (pointers, length(pointers)) == (pointers, length(carried))
        signatures = [(m.captures[1], m.captures[2]) for m in eachmatch(r"^const (_RB_FN_\d+) = RepliBuild\.CxxFunctions\.Signature\((_RB_OWN_\d+), "m, code)]
        @test (signatures, length(signatures)) == (signatures, length(carried))
        # Each is of a type of its own: the constants name the carried keys, once each.
        kinds = Dict(m.captures[1] => m.captures[2] for m in eachmatch(r"^const (_RB_OWN_\d+) = RepliBuild\.CxxObjects\.Kind\(\"((?:[^\"\\]|\\.)*)\", "m, code))
        @test sort!(String[get(kinds, k, "no kind $k") for (_, k) in signatures]) == carried
        @test !occursin(r"@cfunction\(\s*\$", code)
        # A function the compiler's DWARF gave no parameters for (clang 21 and
        # 22: `apply_thread`, whose lambda's class comes first) is described
        # from its demangled name, which spells the type its own way. It names
        # the type the other functions name, whatever its parameter is called.
        named(f) = match(r"function_arg\(NTuple\{\d+, UInt8\}, (_RB_FN_\d+), (Ptr\{[A-Za-z_.]+\}), false, false, \w+\)", only(body(f)))
        @test named("fnl_apply_thread") !== nothing && named("fnl_apply_ref") !== nothing
        @test named("fnl_apply_thread").captures == named("fnl_apply_ref").captures
        @test named("fnl_apply_ref").captures[2] == "Ptr{function_int_int}"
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
        # A type's own name makes one and calls a pointer to one: one method
        # each per name. `function<void (std::string&)>` and `function<void
        # (std::string&&)>` are one name in the module (a Julia name does not
        # say how an argument is taken), so that name makes and calls
        # neither, and the wrap says so.
        jname(k) = RepliBuild.Wrapper._sanitize_cpp_type_name(k)
        shared = sort!(unique(String[jname(k) for k in carried if count(o -> jname(o) == jname(k), carried) > 1]))
        @test length(shared) == 1 && occursin("basic_string", only(shared))
        callable = [m.captures[1] for m in eachmatch(r"^\(f::Ptr\{(function_\w+)\}\)\(args\.\.\.\) = RepliBuild\.CxxFunctions\.call\(_RB_FN_\d+, "m, code)]
        makers = [m.captures[1] for m in eachmatch(r"^(function_\w+)\(f\) = RepliBuild\.CxxFunctions\.make\("m, code)]
        @test allunique(callable) && sort(callable) == sort(makers)
        @test (callable, length(callable)) == (callable, length(carried) - 2)
        @test !(only(shared) in callable)
        @test count("# `$(only(shared))` is also the name of C++ `", code) == 2
        # Text in the C function: lent as a pointer to its characters and
        # their count, and given back through a sink in front of the
        # arguments, with nothing returned.
        V = "Ptr{RepliBuild.CxxFunctions.TextView}"
        K = "sink::Ptr{RepliBuild.CxxFunctions.TextSink}"
        text_entries = [String(m.match) for m in eachmatch(r"^function _rb_fn_entry_\d+\([^\n]*CxxFunctions\.Text[^\n]*$"m, code)]
        @test length(text_entries) == 4
        @test count(e -> occursin("thrown::Ptr{Culonglong}, a1::$V)::Int32", e), text_entries) == 1
        @test count(e -> occursin("thrown::Ptr{Culonglong}, $K, a1::$V)::Cvoid", e), text_entries) == 1
        @test count(e -> occursin("thrown::Ptr{Culonglong}, $K, a1::$V, a2::Int32)::Cvoid", e), text_entries) == 1
        @test count(e -> occursin("thrown::Ptr{Culonglong}, a1::$V)::Cvoid", e), text_entries) == 1
        @test occursin(r"callback\(RepliBuild\.CxxFunctions\.Text, holder, thrown, sink, a1\)", code)
        @test occursin(r"@cfunction\(_rb_fn_entry_\d+, Cvoid, \(Ptr\{Cvoid\}, Ptr\{Culonglong\}, Ptr\{RepliBuild\.CxxFunctions\.TextSink\}, Ptr\{RepliBuild\.CxxFunctions\.TextView\},\)\)", code)
        # A reader is told `String`, in the docstring of the function that
        # takes one and of the type that makes one.
        @test occursin("a Julia function called as `(String) -> String`, or a C++ `", code)
        @test occursin("that calls the Julia function `f` as `(String) -> String`", code)
        # Nothing of the unit's text machinery is a type of the module.
        @test !any(k -> occursin("fn_str", k) || occursin("fn_sink", k) || occursin("fn_lent", k), keys(meta["struct_definitions"]))
    end

    @testset "one type under two spellings is one row" begin
        # What clang 21 and 22 do to `apply_thread`, done to every function
        # that takes a std::function, on whichever compiler runs this: beside
        # each, the same function as the build describes one whose parameters
        # the DWARF did not give, from its demangled name. Every such type then
        # has two keys, and the unit's compiler says which are one type.
        Own = RepliBuild.OwnershipUnit
        FG = RepliBuild.JLCSIRGenerator.FunctionGen
        fns = Any[f for f in meta["functions"]]
        dwarf_keys = Set{String}()
        respelled = 0
        for f in meta["functions"]
            get(f, "parameters_source", "") == "dwarf" || continue
            ps = Any[p for p in f["parameters"] if get(p, "name", "") != "this"]
            keys_here = String[k for k in (FG.std_function_key(String(p["c_type"])) for p in ps) if k !== nothing]
            isempty(keys_here) && continue
            dm = replace(String(f["demangled"]), r"\[abi:[^\]]*\]" => "")
            sp = RepliBuild.Compiler._method_spelling(dm)
            sp === nothing && (sp = Own.function_spelling(dm))
            (sp === nothing || length(sp.parameters) != length(ps)) && continue
            g = deepcopy(f)
            for (p, d) in zip((p for p in g["parameters"] if get(p, "name", "") != "this"), sp.parameters)
                p["c_type"] = String(d)
            end
            g["parameters_source"] = "inferred"
            push!(fns, g)
            union!(dwarf_keys, keys_here)
            respelled += 1
        end
        # The loop ran, and reached every type: each is a parameter somewhere.
        @test respelled >= length(fn_types)
        @test dwarf_keys == Set{String}(keys(fn_types))

        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "fnl_spellings"
        root = "$(escape_string(dir))"
        [compile]
        flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
        [link]
        enable_lto = false
        [wrap]
        language = "cpp"
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        plan = Own.plan(fns, meta["struct_definitions"], meta["record_abi"])
        # Two keys per type before the compiler is asked...
        planned = Set{String}(String(r["key"]) for r in plan["candidates"] if get(r, "function", false) == true)
        @test length(planned) > length(fn_types)
        (files, plan) = Own.generate(cfg, String[], plan)
        @test length(files) == 1
        # ...and one row per type after, under the key the DWARF spells: the
        # rows of the build above.
        rows = sort!(String[String(r["key"]) for r in plan["rows"] if get(r, "function", false) == true])
        @test rows == sort!(collect(String, keys(fn_types)))
        same = Dict(String(s["key"]) => String(s["as"]) for s in plan["same"])
        @test Set(values(same)) == dwarf_keys
        @test length(same) == length(planned) - length(rows)
        @test all(k -> !haskey(fn_types, k), keys(same))
        # Not by cutting `std::` off a name: the two spellings of a type
        # differ inside it too (where `const` stands, what a string is called).
        @test any(((k, as),) -> k != "std::" * as, same)
        @test same["std::function<int (int)>"] == key_of("int (int)>")
        # The unit written asks about each type once.
        unit = read(only(files), String)
        @test count(r"^RB_OWN_FN_ROW\("m, unit) == length(rows)
    end

    @testset "a Julia function, called from Julia" begin
        r = run_isolated(`$(joinpath(SFL_DIR, "probe_functions.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["called_during_the_call", "signatures", "what_is_not_a_function_is_refused", "kept_and_called_later",
                 "alive_while_cpp_holds_it_then_collectable", "a_made_function_is_an_object",
                 "called_back_into_the_library", "an_error_becomes_a_cpp_exception_and_comes_back",
                 "text_in_a_callback",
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
                 "made_from_julia_then_called_from_julia", "text_when_julia_calls", "nothing_left"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
