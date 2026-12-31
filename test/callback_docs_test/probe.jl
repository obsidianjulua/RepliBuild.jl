# Pastes every `@cfunction` example the wrapper's docstrings show, as a user
# would, and has the library call it. ARGS: the wrapper, "c" or "cpp".
include(ARGS[1])
const M = getfield(Main, Symbol(splitext(basename(ARGS[1]))[1]))
const CPP = ARGS[2] == "cpp"
using .M

function probe(f, name)
    v = try f() === true ? "PASS" : "FAIL wrong value" catch e; "FAIL " * first(split(sprint(showerror, e), '\n')) end
    println("PROBE $name: $v")
end
doc(x) = (d = get(Base.Docs.meta(M), Base.Docs.Binding(M, x), nothing);
          d === nothing ? "" : join(string(v.text...) for v in values(d.docs)))
example(x, name) = (m = match(Regex("\\*\\*Callback `$name`\\*\\*.*\\n```julia\\n(.*)\\n```"), doc(x));
                    m === nothing ? error("no example for `$name` in ?$x") : String(m[1]))
# The printed line, with the user's own function in it.
paste(x, name, f) = Core.eval(Main, Meta.parse(replace(example(x, name), "my_callback" => f)))

addr(a, n)::Cint = unsafe_load(Ptr{Cushort}(a)) + n
const TICKS = Ref(0)
tick()::Cvoid = (TICKS[] += 1; nothing)
byte(b, user)::Cint = Cint(b) + unsafe_load(Ptr{Cint}(user))
visit(it, at)::Cvoid = (unsafe_store!(Ptr{Cint}(it), unsafe_load(it).id + 10at); nothing)
outer(inner, x)::Cint = ccall(inner, Cint, (Cint,), x) + 1
pick(m, s) = m == MODE_ON && unsafe_string(s) == "m" ? MODE_ON : MODE_OFF
step_(at, by) = pos(at.row + by, at.col + by)
const TEXT = b"abc\0"
function read_(user, at, p, got)
    at == 5 && (p.row, p.col) == (7, 9) && user == Ptr{Cvoid}(16) || return pointer(TEXT)
    unsafe_store!(got, 3)
    return pointer(TEXT)
end
inc(x)::Cint = x + 1
cmp_(a, b)::Cint = unsafe_load(a).id + unsafe_load(b).id
level(l)::Cint = 3l

probe("typedef_void") do
    r = run_tick(paste(:run_tick, "tick", "tick")); r == 2 && TICKS[] == 2
end
probe("typedef_unnamed_parameters") do
    u = Ref(Cint(7)); GC.@preserve u run_byte(paste(:run_byte, "byte", "byte"), Base.unsafe_convert(Ptr{Cvoid}, u)) == 257
end
probe("pointer_to_a_system_struct") do; run_addr(paste(:run_addr, "cb", "addr")) == 10 end
probe("inline_struct_pointer") do; run_visit(paste(:run_visit, "visit", "visit"), 4) == 66 end
probe("takes_a_callback") do; run_nested(paste(:run_nested, "outer", "outer"), 5) == 11 end
probe("enum") do; run_mode(paste(:run_mode, "pick", "pick")) == 5 end
probe("struct_by_value_both_ways") do; run_pos(paste(:run_pos, "step", "step_")) == 1314 end
probe("variadic_is_text") do
    d = doc(:run_logger); occursin("it is variadic", d) && occursin("(signature: function_ptr(int; const char*, ...)*)", d) && !occursin("@cfunction(", d)
end
probe("misplaced_value_is_text") do
    all(((f, how),) -> (d = doc(f); occursin("it $how `tight` by value", d) && !occursin("@cfunction(", d)),
        ((:run_tight, "takes"), (:run_tight_back, "returns")))
end
probe("members") do
    d = doc(:input)
    in_ = input(Ptr{Cvoid}(16), paste(:input, "read", "read_"), paste(:input, "done", "tick"), C_NULL)
    TICKS[] = 0
    feed(in_) == Int('c') && TICKS[] == 1 && occursin("- `user::Ptr{Cvoid}`\n", d) &&
        occursin("- `read::Ptr{Cvoid}` - Callback function\n", d) && occursin("`note` has no `@cfunction` example: it is variadic", d)
end
probe("array_of_callbacks") do
    run_table(Ref(handlers((paste(:handlers, "table", "inc"), paste(:handlers, "table", "inc"))))) == 21002
end
probe("member_types_unchanged") do; fieldtype(input, :read) === Ptr{Cvoid} && fieldtype(handlers, :table) === NTuple{2,Ptr{Cvoid}} end
# Written where C has it: these records are held as bytes.
function stored(T, off, f)
    buf = zeros(UInt64, 8)
    GC.@preserve buf begin
        p = Ptr{UInt8}(pointer(buf)); unsafe_store!(Ptr{Ptr{Cvoid}}(p + off[2]), off[1]); f(p)
    end
end
probe("member_of_bytes") do; stored(held, (paste(:held, "cmp", "cmp_"), 8), p -> run_held(Ptr{held}(p))) == 41 end
probe("member_of_union") do; stored(slot, (paste(:slot, "call", "inc"), 0), p -> run_slot(Ptr{slot}(p))) == 22 end
probe("member_beside_bitfields") do
    stored(flagged, (paste(:flagged, "level_of", "level"), 8), p -> (unsafe_store!(p, 0x01 | (0x09 << 1)); run_flagged(Ptr{flagged}(p)))) == 27
end
probe("no_callback_no_docstring") do; doc(:plain) == "" end
if CPP
    second(it, out)::Cint = (unsafe_store!(out, 100); unsafe_load(it).id)
    probe("base_member_and_references") do
        d = Derived(paste(:Derived, "first", "inc"), paste(:Derived, "second", "second"))
        run_derived(Ref(d)) == 2 + 6 + 100
    end
end
# Every line that offers an example is one Julia parses and compiles.
probe("every_example_compiles") do
    lines = [m[1] for m in eachmatch(r"^callback = (.*)$"m, read(ARGS[1], String))]
    any_(args...) = nothing
    for l in lines
        ex = Meta.parse(String(l))
        ex.head === :macrocall && ex.args[1] === Symbol("@cfunction") || return false
        Core.eval(M, Expr(:macrocall, ex.args[1], ex.args[2], any_, ex.args[4:end]...)) isa Ptr{Cvoid} || return false
    end
    length(lines) == (CPP ? 16 : 13) || error("$(length(lines)) examples")
end
println("PROBE_DONE")
