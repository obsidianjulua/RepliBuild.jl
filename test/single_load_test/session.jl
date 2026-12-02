# session.jl <replibuild.toml>: build, wrap, load the wrapper and call it in
# ONE process, as a session at the REPL does. The library ends a process that
# loads one file of it twice, so the build must not have loaded the file the
# wrapper is about to.
#
# One `PROBE <name>: PASS|FAIL …` line per case, then `PROBE_DONE`.
using RepliBuild
probe(name, ok, detail = "") = (println("PROBE ", name, ": ", ok ? "PASS" : "FAIL " * string(detail)); flush(stdout))
loads() = count(!isempty, split(get(ENV, "REPLIBUILD_ONCE_LOADED", ""), '|'))

RepliBuild.build(ARGS[1])
probe("built", true)
const wrapper = redirect_stdout(() -> RepliBuild.wrap(ARGS[1]), devnull)
println("PROBE loads_before_wrapper: ", loads())
const M = Base.include(Module(), wrapper)
got = try
    M.once_size_of("four")
catch e
    first(split(sprint(showerror, e), '\n'))
end
probe("called", got == 4, repr(got))
println("PROBE loads: ", loads())
println("PROBE_DONE")
