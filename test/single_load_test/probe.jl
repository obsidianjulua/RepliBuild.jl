# probe.jl <replibuild.toml>: wrap the built fixture and call it, in a process
# of its own (the library ends a process that loads one file of it twice).
#
# One `PROBE <name>: PASS|FAIL …` line per case, then `PROBE_DONE`.
using RepliBuild
probe(name, ok, detail = "") = (println("PROBE ", name, ": ", ok ? "PASS" : "FAIL " * string(detail)); flush(stdout))
attempt(f, name) = try
    f()
catch e
    probe(name, false, first(split(sprint(showerror, e), '\n')))
end

const wrapper = redirect_stdout(() -> RepliBuild.wrap(ARGS[1]), devnull)
const M = Base.include(Module(), wrapper)
# libstdc++ tags a function that returns a string (`greet[abi:cxx11]`).
fn(name) = getfield(M, first(s for s in (Symbol(name), Symbol(name, "_abi_cxx11")) if isdefined(M, s)))

attempt("guarded") do
    probe("guarded", M.once_guarded() === true)
end
attempt("string_parameter_and_return") do
    got = fn("once_greet")("Ada")
    probe("string_parameter_and_return", got == "hello, Ada", repr(got))
end
attempt("string_built_by_the_library") do
    s = "abcdef"
    got = GC.@preserve s fn("once_head")(pointer(s), 3)
    probe("string_built_by_the_library", got == "abc", repr(got))
end
attempt("string_parameter") do
    got = M.once_size_of("four")
    probe("string_parameter", got == 4, repr(got))
end
println("PROBE_DONE")
