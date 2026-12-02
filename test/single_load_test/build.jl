# build.jl <replibuild.toml>: build the fixture in a process of its own. The
# library ends the process that loads one file of it twice, so a build that
# does is a dead child.
#
# One `PROBE <name>: PASS|FAIL …` line per case, then `PROBE_DONE`.
using RepliBuild
probe(name, ok, detail = "") = (println("PROBE ", name, ": ", ok ? "PASS" : "FAIL " * string(detail)); flush(stdout))

RepliBuild.build(ARGS[1])
probe("build", true)
# What the library recorded in this process's environment: one entry per file
# of it this process loaded. The build loads none.
loaded = count(!isempty, split(get(ENV, "REPLIBUILD_ONCE_LOADED", ""), '|'))
println("PROBE loads: ", loaded)
println("PROBE_DONE")
