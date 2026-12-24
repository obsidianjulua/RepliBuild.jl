# probe.jl <wrapper> <c|cpp> <case>: one shape of a call whose result points
# into its own argument, the way a user writes it, made until the collector has
# run inside the wrapper's read.
#
# The strings are larger than the largest block glibc's malloc ever keeps for
# itself (32 MiB), so one the collector frees is unmapped there and then: a
# read of it ends this process, every time, and is never a right answer by luck.
# Each call allocates one such string and reads another, which is far past what
# Julia lets pile up between two collections. One case per process, since the
# first that fails is the last.
const M = Base.include(Module(), ARGS[1])
const CPP = ARGS[2] == "cpp"
const N = 40 * 2^20
const ROUNDS = 12

const skip = M.cr_skip
const find = M.cr_find
const second = M.cr_second
const put = M.cr_put

# "  " and N of one letter; the letter changes with the round, so an answer
# from another round's memory is a wrong one.
letter(i) = Char('a' + i % 26)
text(i) = "  " * string(letter(i))^N
right(s, i) = s isa String && sizeof(s) == N && all(==(UInt8(letter(i))), codeunits(s))

# A part of a longer string: the wrapper's own copy is the only one.
@noinline a_substring(big) = skip(SubString(big, 1, lastindex(big)))
# A string made for the call.
@noinline a_temporary(i) = skip(string("  ", string(letter(i))^N))
# A string this function has no use for after the call.
@noinline function a_dead_local(i)
    s = text(i)
    return find(s, Int(letter(i)))
end
# The second of two, each made for the call.
@noinline the_second(i) = second(string("x", i), string(string(letter(i))^N))
# strcpy: the result is the buffer it wrote.
@noinline a_buffer(i) = put(Vector{UInt8}(undef, N + 1), string(string(letter(i))^N))
# The same, by a caller that holds the string itself: right with any wrapper.
@noinline function a_held(i)
    s = text(i)
    return GC.@preserve s skip(s)
end
# The fixed text of a variadic call, and the string in its tail.
@noinline a_fixed_text(i) = M.cr_pickf_Cstring(0, SubString(text(i), 3), "tail")
@noinline a_tail(i) = M.cr_pickf_Cstring(1, "fixed", SubString(text(i), 3))
# What owns its result, and what takes no string.
@noinline an_owned(i) = M.cr_dup(SubString(text(i), 3))

const CASES = Dict("substring" => i -> a_substring(text(i)), "temporary" => a_temporary,
                   "dead_local" => a_dead_local, "second" => the_second, "buffer" => a_buffer, "held" => a_held)
CPP || merge!(CASES, Dict("fixed_text" => a_fixed_text, "tail" => a_tail, "owned" => an_owned))

function main(name)
    f = CASES[name]
    before = Base.gc_num().pause
    good = count(i -> right(Base.invokelatest(f, i), i), 1:ROUNDS)
    pauses = Base.gc_num().pause - before
    ok = good == ROUNDS && pauses > 0
    println("PROBE ", name, ": ", ok ? "PASS" : "FAIL $good of $ROUNDS right, $pauses collections")
end
main(ARGS[3])
println("PROBE_DONE")
