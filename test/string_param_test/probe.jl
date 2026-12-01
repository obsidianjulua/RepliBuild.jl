# Subprocess probe for test_string_param_refusal_live.jl: loads the wrappers of
# test/string_param_test's two libraries and gives every std::string parameter
# a Julia string and the address of a string the library made. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <ref wrapper> <val wrapper>

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(unique(p)[1:min(end, 6)], "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
end

# A module that fails to load ends the probe here, with no PROBE_DONE.
const R = include(ARGS[1])
const V = include(ARGS[2])
const R_TEXT = read(ARGS[1], String)
const V_TEXT = read(ARGS[2], String)

function same(p, what, got, want)
    isequal(got, want) || push!(p, "$what = $(repr(got)), not $(repr(want))")
end

# What a call did: `(:value, v)` or `(:threw, the exception)`.
outcome(f) = try (:value, f()) catch e; (:threw, e) end

# A call that must be refused: an ArgumentError that names the function and
# the parameter and says what to pass.
function refused(p, what, f, fname, arg)
    kind, x = outcome(f)
    kind === :value && return push!(p, "$what returned $(repr(x)): a Julia string read as the C++ object")
    x isa ArgumentError || return push!(p, "$what threw a $(typeof(x)), not an ArgumentError")
    msg = sprint(showerror, x)
    occursin("$fname: cannot pass a Julia string", msg) || push!(p, "$what: the message does not name `$fname`: $msg")
    occursin("(`$arg`)", msg) || push!(p, "$what: the message does not name the parameter `$arg`")
    occursin("Pass a pointer to an existing", msg) || push!(p, "$what: the message does not say what to pass")
end

# The body of `function <name>(` in a wrapper's text, and whether it builds a
# std::string for a parameter. A function the wrapper does not have is an
# error here, never "does not build".
function body(text, name)
    m = match(Regex("\\nfunction $name\\(.*?\\nend", "s"), text)
    m === nothing && error("the wrapper has no function `$name`")
    return String(m.match)
end
builds(text, name) = occursin("RepliBuild.StdStrings.string_arg(", body(text, name))

# A `char` string taken by `const&` or by value: where the wrapper builds the
# object the call is right, and where it cannot the call is refused. Never a
# third thing: it used to be the size C++ read out of the Julia string's
# characters (52 for "hello" on a libc++ host).
function built_or_refused(p, text, name, call, want, arg)
    if builds(text, name)
        same(p, "$name, built", outcome(call), (:value, Cint(want)))
    else
        refused(p, name, call, name, arg)
    end
end

probe("const_ref_is_built_or_refused") do p
    built_or_refused(p, R_TEXT, "ref_len", () -> R.ref_len("hello"), 5, "s")
    built_or_refused(p, R_TEXT, "ref_len", () -> R.ref_len(SubString("hello world", 1, 5)), 5, "s")
    built_or_refused(p, V_TEXT, "val_len", () -> V.val_len("hello"), 5, "s")
    built_or_refused(p, V_TEXT, "val_len_v", () -> V.val_len_v("hello"), 5, "s")
    println("PROBE string_arm_ref: ", builds(R_TEXT, "ref_len") ? "built" : "refused")
    println("PROBE string_arm_val: ", builds(V_TEXT, "val_len") ? "built" : "refused")
end

# Two string parameters and an integer between them: each one is refused by
# its own name, or both are built.
probe("each_parameter_by_its_own_name") do p
    if builds(R_TEXT, "ref_two")
        same(p, "ref_two(\"ab\", 3, \"wxyz\")", R.ref_two("ab", 3, "wxyz"), 40302)
        same(p, "ref_two(\"ab\", 3, made)", R.ref_two("ab", 3, R.ref_made()), 190302)
    else
        refused(p, "ref_two(\"ab\", 3, made)", () -> R.ref_two("ab", 3, R.ref_made()), "ref_two", "a")
        refused(p, "ref_two(made, 3, \"wxyz\")", () -> R.ref_two(R.ref_made(), 3, "wxyz"), "ref_two", "b")
    end
end

# A wide string is never built from a Julia string, on any host.
probe("wide_string_refuses_a_julia_string") do p
    for (text, name) in ((R_TEXT, "wide_len"), (V_TEXT, "wval_len"), (V_TEXT, "wval_len_v"))
        builds(text, name) && push!(p, "the wrapper builds a std::wstring from a Julia string in $name")
    end
    refused(p, "wide_len(\"abc\")", () -> R.wide_len("abc"), "wide_len", "s")
    refused(p, "wval_len(\"abc\")", () -> V.wval_len("abc"), "wval_len", "s")
    refused(p, "wval_len_v(\"abc\")", () -> V.wval_len_v("abc"), "wval_len_v", "s")
end

# A pointer to a string, and an out-parameter: the address of an object.
probe("address_of_a_string_refuses_a_julia_string") do p
    refused(p, "ptr_len(\"hello\")", () -> R.ptr_len("hello"), "ptr_len", "s")
    refused(p, "ref_fill(\"hello\", 3)", () -> R.ref_fill("hello", 3), "ref_fill", "out")
end

# The library's own strings pass by address, as before.
probe("existing_strings_pass_by_address") do p
    same(p, "ref_len(ref_made())", R.ref_len(R.ref_made()), 19)
    same(p, "ref_two(made, 3, made)", R.ref_two(R.ref_made(), 3, R.ref_made()), 190319)
    same(p, "wide_len(wide_made())", R.wide_len(R.wide_made()), 4)
    same(p, "ptr_len(ref_made())", R.ptr_len(R.ref_made()), 19)
    same(p, "ptr_len(C_NULL)", R.ptr_len(C_NULL), -1)
    R.ref_fill(R.ref_owned(), 4)
    same(p, "ref_len(ref_owned()) after ref_fill(…, 4)", R.ref_len(R.ref_owned()), 4)
    same(p, "val_len(val_made())", V.val_len(V.val_made()), 19)
    same(p, "val_len_v(val_made())", V.val_len_v(V.val_made()), 19)
    same(p, "wval_len(wval_made())", V.wval_len(V.wval_made()), 4)
    same(p, "wval_len_v(wval_made())", V.wval_len_v(V.wval_made()), 4)
end

# A function that cannot throw is a plain call where the wrapper builds
# nothing, and Julia's own conversion refuses a string at a pointer that is
# not to characters. Its value, or an error.
probe("plain_call_never_reads_a_julia_string") do p
    kind, x = outcome(() -> R.ref_len_quiet("hello"))
    kind === :value && same(p, "ref_len_quiet(\"hello\")", x, Cint(5))
    same(p, "ref_len_quiet(ref_made())", R.ref_len_quiet(R.ref_made()), 19)
end

println("PROBE_DONE")
