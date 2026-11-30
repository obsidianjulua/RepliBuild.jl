# =============================================================================
# A register-class record's stack slot covers the record (2026-11-29)
#
# A by-value record that travels in registers crosses a thunk through a stack
# slot: the record is stored whole into it and the registers are read back from
# it (an argument), or the registers are stored and the record loaded whole (a
# return). The lowering sized that slot by the registers alone. A record can be
# longer than its registers:
#
#     struct tail { int a; char b[3]; char c; int : 7; };   12 bytes, one register
#     struct alignas(16) al { double d; };                  16 bytes, one register
#
# On x86-64 SysV an eightbyte no member is in has no class and no register, so
# the slot was 8 bytes and the store of the record ran 4 or 8 bytes past it.
# What lay there was the backend's choice. In the thunk of
# `int take_tail(struct tail, struct tail)` it was the saved copy of a
# callee-saved register, which came back changed: the caller, Julia's own
# compiled code, then segfaulted or did not, by what it kept in that register
# (found by PR #161's live test on CI's Julia 1.13.2; the same test passed on
# 1.13.4, 1.14 and AArch64).
#
# The rule checked here holds on every target and is read off the module's
# LLVM IR: every record stored whole into a stack slot, and every record loaded
# whole from one, fits in that slot. Luck does not enter into it, which is why
# this is the regression test and the live call is not.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

# The size and alignment of a type as LLVM IR spells it (`i64`, `ptr`,
# `[4 x i8]`, `{ i64, double }`, `<{ i8, i64 }>`, `%tail`). `named` is the
# module's `%name = type …` lines.
function rs_split(body::AbstractString)
    parts = String[]
    depth = 0
    start = firstindex(body)
    for i in eachindex(body)
        c = body[i]
        c in ('{', '[', '<') && (depth += 1)
        c in ('}', ']', '>') && (depth -= 1)
        if c == ',' && depth == 0
            push!(parts, strip(body[start:prevind(body, i)]))
            start = nextind(body, i)
        end
    end
    last = strip(body[start:end])
    isempty(last) || push!(parts, last)
    return parts
end

function rs_layout(t::AbstractString, named::AbstractDict = Dict{String,String}())
    t = strip(t)
    t == "ptr" && return (8, 8)
    t == "float" && return (4, 4)
    t == "double" && return (8, 8)
    t in ("fp128", "x86_fp80") && return (16, 16)
    m = match(r"^i(\d+)$", t)
    if m !== nothing
        bytes = cld(parse(Int, m.captures[1]), 8)
        return (bytes, min(nextpow(2, bytes), 16))
    end
    m = match(r"^\[(\d+) x (.*)\]$"s, t)
    if m !== nothing
        (size, align) = rs_layout(m.captures[2], named)
        return (parse(Int, m.captures[1]) * size, align)
    end
    startswith(t, "%") && haskey(named, t) && return rs_layout(named[t], named)
    m = match(r"^(<)?\{(.*)\}>?$"s, t)
    m === nothing && error("test_register_slot_live.jl cannot size the type `$t`")
    packed = m.captures[1] !== nothing
    at = 0
    most = 1
    for part in rs_split(m.captures[2])
        (size, align) = rs_layout(part, named)
        packed && (align = 1)
        at = cld(at, align) * align + size
        most = max(most, align)
    end
    return (cld(at, most) * most, most)
end

rs_size(t, named = Dict{String,String}()) = rs_layout(t, named)[1]

# Every whole-record store into, and load from, a stack slot in a module's
# LLVM IR: (the record's size, the slot's size, what to call it), and the
# number of stack slots read.
function rs_record_slots(ll::AbstractString)
    named = Dict{String,String}()
    for m in eachmatch(r"^(%[\w.]+) = type (.*)$"m, ll)
        named[m.captures[1]] = m.captures[2]
    end
    found = Tuple{Int,Int,String}[]
    nslots = 0
    # A value's name is its function's own, so each body is read by itself.
    for body in eachmatch(r"^define [^\n]*\{\n.*?^\}"ms, ll)
        slots = Dict{String,String}()
        for m in eachmatch(r"^\s*(%[\w.]+) = alloca (.*?), i64 1\b"m, body.match)
            slots[m.captures[1]] = m.captures[2]
        end
        nslots += length(slots)
        note(record, slot) = push!(found, (rs_size(record, named), rs_size(slots[slot], named),
                                           "$record in a slot of $(slots[slot])"))
        for m in eachmatch(r"^\s*store (%[\w.]+) %[\w.]+, ptr (%[\w.]+)"m, body.match)
            (haskey(named, m.captures[1]) && haskey(slots, m.captures[2])) && note(m.captures[1], m.captures[2])
        end
        for m in eachmatch(r"^\s*%[\w.]+ = load (%[\w.]+), ptr (%[\w.]+)"m, body.match)
            (haskey(named, m.captures[1]) && haskey(slots, m.captures[2])) && note(m.captures[1], m.captures[2])
        end
    end
    return (found, nslots)
end

if requires("a register-class record's slot covers the record", :libJLCS)

using RepliBuild: JLCSIRGenerator, DWARFParser
using RepliBuild.MLIRNative: create_context, parse_module, lower_to_llvm, emit_llvmir

@testset "A register-class record's stack slot covers the record" begin
    @testset "the test's own measure of a type" begin
        named = Dict("%tail" => "{ i32, [3 x i8], i8, [4 x i8] }", "%al" => "{ double, [8 x i8] }")
        @test rs_size("i64") == 8
        @test rs_size("ptr") == 8
        @test rs_size("%tail", named) == 12
        @test rs_size("%al", named) == 16
        @test rs_size("{ i64, [4 x i8] }") == 16
        @test rs_size("{ i64, double }") == 16
        @test rs_size("<{ i8, i64 }>") == 9
        @test rs_size("[2 x i64]") == 16
        @test rs_size("{ %tail, i8 }", named) == 16
    end

    vtinfo = DWARFParser.VtableInfo(Dict{String,DWARFParser.ClassInfo}(),
                                    Dict{String,UInt64}(), Dict{String,UInt64}())
    member(name, c_type, size, offset) =
        Dict{String,Any}("name" => name, "c_type" => c_type, "size" => size, "offset" => offset)
    # `tail`'s last four bytes hold an unnamed bitfield, which DWARF does not
    # describe: no member is there. `al` is aligned beyond its one member.
    tail = Dict{String,Any}("kind" => "struct", "byte_size" => "0xc",
        "members" => [member("a", "int", 4, 0), member("b", "char[3]", 3, 4), member("c", "char", 1, 7)])
    al = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "alignment" => 16,
        "members" => [member("d", "double", 8, 0)])
    mkfn(name; ret = "void", params = String[]) = Dict{String,Any}(
        "mangled" => name, "name" => name, "demangled" => "$(name)()",
        "return_type" => Dict{String,Any}("c_type" => ret, "size" => 0, "julia_type" => "Any"),
        "parameters" => [Dict{String,Any}("name" => "p$i", "c_type" => p, "size" => 0)
                         for (i, p) in enumerate(params)],
        "is_method" => false, "is_vararg" => false, "exported" => true, "is_noexcept" => false)
    metadata = Dict{String,Any}(
        "language" => "c++",
        "struct_definitions" => Dict{String,Any}("tail" => tail, "al" => al),
        "functions" => Any[mkfn("take_tail"; ret = "int", params = ["tail", "tail"]),
                           mkfn("give_tail"; ret = "tail", params = ["int"]),
                           mkfn("take_al"; ret = "double", params = ["al"]),
                           mkfn("give_al"; ret = "al", params = ["double"])])

    ir = JLCSIRGenerator.generate_jlcs_ir(vtinfo, metadata)
    abi = RepliBuild.host_record_abi()
    if abi === :sysv
        # The shape this is about: one register for a record longer than it.
        @test occursin("callee = @take_tail, sysv_args = [\"regs:int\", \"regs:int\"]", ir)
        @test occursin("callee = @give_tail, sysv_ret = \"regs:int\"", ir)
        @test occursin("callee = @take_al, sysv_args = [\"regs:sse\"]", ir)
        @test occursin("callee = @give_al, sysv_ret = \"regs:sse\"", ir)
    end

    ctx = create_context()
    mod = parse_module(ctx, ir)
    @test lower_to_llvm(mod)
    ll = joinpath(mktempdir(), "slots.ll")
    @test emit_llvmir(mod, ll)
    (found, slots) = rs_record_slots(read(ll, String))
    @test slots > 0

    short = [what for (record, slot, what) in found if slot < record]
    @test short == String[]
    # Vacuity: on SysV each of the five record crossings goes through one slot.
    # Elsewhere a record may cross with no store or load of the whole record
    # in the thunk; what is found is still checked.
    if abi === :sysv
        @test length(found) == 5
        @test count(f -> f[1] == 12, found) == 3
        @test count(f -> f[1] == 16, found) == 2
    else
        @info "register slots on $abi: $(length(found)) whole-record stores and loads checked"
    end
end

end # requires
