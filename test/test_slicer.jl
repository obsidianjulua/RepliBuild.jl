#!/usr/bin/env julia
# Slicer (llvmcall slicing M2) — fixture-gated tests.
#
# Slices functions out of the promoted slice_test module and asserts:
#   1. Structural invariant: every produced slice holds exactly ONE definition
#      (the target); everything reached is declared, internal constants may be
#      embedded, and the module verifies.
#   2. Boundary policy: mutable statics come through as declarations of their
#      promoted __rb_* names — never as embedded definitions.
#   3. Behavior through Base.llvmcall against the RTLD_GLOBAL-loaded .so,
#      including BOTH coherence directions of the cJSON divergence class:
#      Tier-3 writes / Tier-1 reads AND Tier-1 writes / Tier-3 reads.
#   4. Hazard reporting (setjmp family) and refusals (varargs target).
#   5. The slice cache round-trips.
#   6. The declared-symbol contract: `declares` names exactly what ORC must
#      resolve, including the promoted name of a hidden-visibility callee, and
#      the M3 pre-flight demotes a slice with an unresolvable declare instead of
#      letting it deadlock the JIT.
#   7. Every read whose LLVM.jl spelling changed meaning between 9 and 10
#      answers the same on both. Synthetic IR, run first: it needs no fixture,
#      so it still reports where the machine-local slice_test toml is missing.
#   8. A throw while slicing one target is that target's refusal, never cached,
#      and the other targets still slice; an interrupt still propagates.
#      Synthetic IR, also run first.
#   9. The slice cache holds one module per libLLVM major: a new key removes
#      the keys it replaces and keeps another major's. Synthetic IR, run first.
#
# Usage: julia --project=. test/test_slicer.jl

using Test
using Libdl
using RepliBuild

const Slicer = RepliBuild.Slicer

# Each global and attribute here is one the Slicer reads through a call that
# LLVM.jl 10 kept but changed: an attribute's kind became a Symbol,
# `isconstant(gv)` became "is an LLVM Constant" (true for every global),
# `unnamed_addr` became an enum and `local_unnamed_addr` went away, and
# `inline_asm!` went away (on 9, the form the Slicer called appended "").
const LLVMJL_PROBE_IR = """
module asm "# replibuild slicer probe"

@mut_sig = internal global i64 0
@mut_lua = internal local_unnamed_addr global i64 0
@tab_ua = internal unnamed_addr constant [2 x i64] [i64 1, i64 2]
@tab_lua = internal local_unnamed_addr constant [2 x i64] [i64 3, i64 4]
@tab_sig = internal constant [2 x i64] [i64 5, i64 6]

define i64 @reads_mut_sig() {
  %v = load i64, ptr @mut_sig
  ret i64 %v
}

define i64 @reads_mut_lua() {
  %v = load i64, ptr @mut_lua
  ret i64 %v
}

define i64 @reads_tab_ua(i64 %i) {
  %p = getelementptr [2 x i64], ptr @tab_ua, i64 0, i64 %i
  %v = load i64, ptr %p
  ret i64 %v
}

define i64 @reads_tab_lua(i64 %i) {
  %p = getelementptr [2 x i64], ptr @tab_lua, i64 0, i64 %i
  %v = load i64, ptr %p
  ret i64 %v
}

define ptr @addr_tab_sig() {
  ret ptr @tab_sig
}

define i64 @kept_out_of_line(i64 %x) #0 {
  %r = add i64 %x, 1
  ret i64 %r
}

declare i32 @rb_custom_returns_twice(ptr) #1

define i32 @calls_returns_twice(ptr %buf) {
  %r = call i32 @rb_custom_returns_twice(ptr %buf) #1
  ret i32 %r
}

attributes #0 = { noinline }
attributes #1 = { returns_twice }
"""

@testset "Slicer: reads that changed meaning in LLVM.jl 10" begin
    ll = joinpath(mktempdir(), "llvmjl_probe_abi.ll")
    write(ll, LLVMJL_PROBE_IR)
    # One call per target: a throw while slicing one (the verifier rejecting
    # `noinline` + `alwaysinline`) must not hide what the others answer.
    slice(t) = Slicer.slice_function(ll, t)

    @testset "a mutable static is refused as mutable, whatever its marker" begin
        # `isconstant(gv)` is true for every global on LLVM.jl 10. Read that way,
        # @mut_lua is embedded (a second copy of live state) and @mut_sig is
        # refused as an "address-significant internal constant".
        for (fn, gv) in (("reads_mut_sig", "mut_sig"), ("reads_mut_lua", "mut_lua"))
            r = slice(fn)
            @test !Slicer.sliced(r)
            @test occursin("mutable global '$gv'", something(r.refusal, ""))
        end
    end

    @testset "both unnamed_addr markers embed a constant; no marker refuses" begin
        for (fn, gv, marker) in (("reads_tab_ua", "tab_ua", "unnamed_addr"),
                                 ("reads_tab_lua", "tab_lua", "local_unnamed_addr"))
            r = slice(fn)
            @test Slicer.sliced(r)
            @test r.n_embedded_constants == 1
            @test occursin("@$gv = internal $marker constant", something(r.ir, ""))
        end
        r = slice("addr_tab_sig")
        @test !Slicer.sliced(r)
        @test occursin("address-significant internal constant 'tab_sig'",
                       something(r.refusal, ""))
    end

    @testset "function attributes are seen" begin
        # The control: a target without `noinline` does get `alwaysinline`, so
        # its absence below is the `noinline` check working, not a no-op.
        rt = slice("calls_returns_twice")
        @test Slicer.sliced(rt)
        @test :setjmp_family in rt.hazards     # by attribute: the name is unlisted
        @test !("rb_custom_returns_twice" in Slicer.SETJMP_FAMILY)
        @test "rb_custom_returns_twice" in rt.declares
        @test occursin("alwaysinline", something(rt.ir, ""))

        rn = slice("kept_out_of_line")
        @test Slicer.sliced(rn)
        @test :noinline in rn.hazards
        @test !occursin("alwaysinline", something(rn.ir, ""))
    end

    @testset "module asm is reported and cleared" begin
        sliced_names = ["reads_tab_ua", "reads_tab_lua", "calls_returns_twice",
                        "kept_out_of_line"]
        checked = 0
        for fn in sliced_names
            r = slice(fn)
            Slicer.sliced(r) || continue
            @test :module_asm in r.hazards
            @test !occursin("module asm", r.ir)
            checked += 1
        end
        @test checked == length(sliced_names)
    end
end

# `optnone` without `noinline` is IR the verifier rejects. The Slicer copies a
# target's attributes verbatim, so this target's slice fails `LLVM.verify` in
# `_extract!`, the call the LLVM.jl 10 `noinline` + `alwaysinline` break threw
# from. The input is never verified (it has no debug-info version flag), so it
# parses. The variadic target is the contrast: a policy refusal, not an error.
const SLICER_ERROR_PROBE_IR = """
define i64 @fails_verify(i64 %x) #0 {
  %r = mul i64 %x, 3
  ret i64 %r
}

define i64 @plain(i64 %x) {
  %r = add i64 %x, 1
  ret i64 %r
}

define i64 @varargs_target(i64 %n, ...) {
  ret i64 %n
}

attributes #0 = { optnone }
"""

# A module as promotion leaves one: every exported definition has its
# `__rb_<lib>_` alias. Each target here calls a function of the library, and
# what is asked is whether the slice holds that function's body.
const EMBED_PROBE_IR = """
@counter = global i64 0
@__rb_emb_counter = alias i64, ptr @counter
@tab = internal unnamed_addr constant [2 x double] [double 1.0, double 2.0]

define double @cube(double %x) #0 {
  %a = fmul double %x, %x
  %b = fmul double %a, %x
  ret double %b
}
@__rb_emb_cube = alias double (double), ptr @cube

define double @calls_cube(double %x) {
  %c = call double @cube(double %x)
  %d = fadd double %c, %x
  ret double %d
}

define double @leaf(double %x) {
  %p = getelementptr [2 x double], ptr @tab, i64 0, i64 1
  %k = load double, ptr %p
  %r = fmul double %x, %k
  ret double %r
}
@__rb_emb_leaf = alias double (double), ptr @leaf

define double @mid(double %x) {
  %r = call double @leaf(double %x)
  ret double %r
}
@__rb_emb_mid = alias double (double), ptr @mid

define double @top(double %x) {
  %r = call double @mid(double %x)
  ret double %r
}

define double @calls_and_takes(double %x, ptr %out) {
  store ptr @cube, ptr %out
  %c = call double @cube(double %x)
  ret double %c
}

define i64 @bump() {
  %v = load i64, ptr @counter
  %n = add i64 %v, 1
  store i64 %n, ptr @counter
  ret i64 %n
}
@__rb_emb_bump = alias i64 (), ptr @bump

define i64 @calls_bump() {
  %r = call i64 @bump()
  ret i64 %r
}

declare i32 @rb_emb_returns_twice(ptr) #1

define i32 @uses_rt(ptr %b) {
  %r = call i32 @rb_emb_returns_twice(ptr %b) #1
  ret i32 %r
}
@__rb_emb_uses_rt = alias i32 (ptr), ptr @uses_rt

define i32 @calls_uses_rt(ptr %b) {
  %r = call i32 @uses_rt(ptr %b)
  ret i32 %r
}

declare i32 @printf(ptr, ...)

define i32 @logs(i32 %x) {
  %r = call i32 (ptr, ...) @printf(ptr null, i32 %x)
  ret i32 %r
}
@__rb_emb_logs = alias i32 (i32), ptr @logs

define i32 @calls_logs(i32 %x) {
  %r = call i32 @logs(i32 %x)
  ret i32 %r
}

define i64 @fact(i64 %n) {
entry:
  %z = icmp eq i64 %n, 0
  br i1 %z, label %one, label %rec
one:
  ret i64 1
rec:
  %m = sub i64 %n, 1
  %f = call i64 @fact(i64 %m)
  %r = mul i64 %n, %f
  ret i64 %r
}
@__rb_emb_fact = alias i64 (i64), ptr @fact

define i64 @calls_fact(i64 %n) {
  %r = call i64 @fact(i64 %n)
  ret i64 %r
}

define ptr @self_address() {
  ret ptr @self_address
}
@__rb_emb_self_address = alias ptr (), ptr @self_address

define ptr @calls_self_address() {
  %r = call ptr @self_address()
  ret ptr %r
}

define weak double @weak_fn(double %x) {
  ret double %x
}

define double @calls_weak(double %x) {
  %r = call double @weak_fn(double %x)
  ret double %r
}

define double @no_alias(double %x) {
  ret double %x
}

define double @calls_no_alias(double %x) {
  %r = call double @no_alias(double %x)
  ret double %r
}

BIG_BODY

define i64 @calls_big(i64 %x) {
  %r = call i64 @big(i64 %x)
  ret i64 %r
}

attributes #0 = { noinline }
attributes #1 = { returns_twice }
"""

@testset "Slicer: a slice holds the bodies of the library functions it calls" begin
    # A function over the budget: one more instruction than a slice may take in.
    n = Slicer.EMBED_INSTRUCTION_BUDGET
    big = "define i64 @big(i64 %x) {\n" *
          join(("  %v$i = add i64 %$(i == 1 ? "x" : "v$(i - 1)"), 1\n" for i in 1:n)) *
          "  ret i64 %v$n\n}\n@__rb_emb_big = alias i64 (i64), ptr @big\n"
    ll = joinpath(mktempdir(), "embed_probe_abi.ll")
    write(ll, replace(EMBED_PROBE_IR, "BIG_BODY" => big))
    slice(t) = Slicer.slice_function(ll, t)
    defines(r, f) = occursin(Regex("^define internal [^\\n]*@$f\\(", "m"), something(r.ir, ""))
    declares(r, f) = occursin(Regex("^declare [^\\n]*@$f\\(", "m"), something(r.ir, ""))

    @testset "a called function's body is in the slice, as a local copy" begin
        r = slice("calls_cube")
        @test Slicer.sliced(r)
        @test r.n_embedded_fns == 1
        @test defines(r, "cube")
        @test !("__rb_emb_cube" in r.declares) && isempty(r.declares)
        # What the compiler said of the callee is kept: it is not inlined by order.
        @test occursin("noinline", r.ir)
    end

    @testset "and so are the bodies that body calls, with their constants" begin
        r = slice("top")
        @test r.n_embedded_fns == 2
        @test defines(r, "mid") && defines(r, "leaf")
        @test r.n_embedded_constants == 1 && isempty(r.declares)
    end

    @testset "a mutable global of a kept body stays the library's one copy" begin
        r = slice("calls_bump")
        @test r.n_embedded_fns == 1 && defines(r, "bump")
        @test r.declares == ["__rb_emb_counter"]
        @test occursin(r"^@__rb_emb_counter = external "m, r.ir)
        @test !occursin("@counter", r.ir)
    end

    @testset "a recursive callee is kept and calls its own copy" begin
        r = slice("calls_fact")
        @test r.n_embedded_fns == 1 && defines(r, "fact") && isempty(r.declares)
    end

    @testset "a call of printf inside a kept body is the one hazard it may add" begin
        r = slice("calls_logs")
        @test r.n_embedded_fns == 1 && defines(r, "logs")
        @test r.hazards == [:varargs_callee] && r.declares == ["printf"]
    end

    @testset "a function whose address is used stays a declaration" begin
        # The slice's copy would have another address than the library's.
        r = slice("calls_and_takes")
        @test Slicer.sliced(r) && r.n_embedded_fns == 0
        @test declares(r, "__rb_emb_cube") && r.declares == ["__rb_emb_cube"]
        # Its own address, taken in its own body.
        r = slice("calls_self_address")
        @test Slicer.sliced(r) && r.n_embedded_fns == 0
        @test r.declares == ["__rb_emb_self_address"]
    end

    @testset "a body that would cost the slice a hazard stays in the library" begin
        # `uses_rt` calls a returns_twice function. Kept, the slice would be
        # gated as setjmp code; declared, the call runs in the library as before.
        r = slice("calls_uses_rt")
        @test Slicer.sliced(r) && r.n_embedded_fns == 0
        @test isempty(r.hazards) && r.declares == ["__rb_emb_uses_rt"]
    end

    @testset "a weak callee and one with no alias are what they were" begin
        r = slice("calls_weak")
        @test Slicer.sliced(r) && r.n_embedded_fns == 0 && :weak in r.hazards
        r = slice("calls_no_alias")
        @test !Slicer.sliced(r)
        @test occursin("no `__rb_` alias", something(r.refusal, ""))
    end

    @testset "a callee over the budget stays a declaration" begin
        r = slice("calls_big")
        @test Slicer.sliced(r) && r.n_embedded_fns == 0
        @test r.declares == ["__rb_emb_big"]
    end

    @testset "asked without bodies, every slice is declarations only" begin
        targets = ["calls_cube", "top", "calls_bump", "calls_fact", "calls_logs"]
        lean = Slicer.slice_library(ll; targets, embed_callees = false)
        for t in targets
            @test Slicer.sliced(lean[t]) && lean[t].n_embedded_fns == 0
            @test !occursin("define internal", lean[t].ir)
        end
        @test lean["calls_cube"].declares == ["__rb_emb_cube"]
        @test lean["top"].declares == ["__rb_emb_mid"]
        @test_throws ErrorException Slicer.slice_library(ll; targets, embed_callees = false,
                                                         cache_dir = mktempdir())
    end

    @testset "every slice here runs through llvmcall" begin
        # Nothing to resolve in these three, so no library is needed to call
        # them. Asserted first: a slice with a declaration nothing resolves
        # makes the JIT wait forever, where this file would hang, not fail.
        clean = all(t -> isempty(slice(t).declares), ("calls_cube", "top", "calls_fact"))
        @test clean
        clean || return
        ir = slice("calls_cube").ir
        f = @eval x -> Base.llvmcall(($ir, "calls_cube"), Cdouble, Tuple{Cdouble}, x)
        @test Base.invokelatest(f, 3.0) == 30.0
        ir = slice("top").ir
        g = @eval x -> Base.llvmcall(($ir, "top"), Cdouble, Tuple{Cdouble}, x)
        @test Base.invokelatest(g, 4.0) == 8.0
        ir = slice("calls_fact").ir
        h = @eval n -> Base.llvmcall(($ir, "calls_fact"), Int64, Tuple{Int64}, n)
        @test Base.invokelatest(h, 5) == 120
    end
end

@testset "Slicer: a throw while slicing one target is that target's refusal" begin
    dir = mktempdir()
    ll = joinpath(dir, "error_probe_abi.ll")
    write(ll, SLICER_ERROR_PROBE_IR)
    cache = joinpath(dir, "cache")
    # The failing target goes first, so the loop has to carry on past it.
    targets = ["fails_verify", "plain", "varargs_target"]
    R1 = Slicer.slice_library(ll; targets=targets, cache_dir=cache)

    bad = R1["fails_verify"]
    reason = something(bad.refusal, "")
    @test !Slicer.sliced(bad)
    @test Slicer.errored(bad)
    @test bad.hazards == [:slicer_error]
    # The reason names the exception and the Slicer frame it came through, on
    # one line, with LLVM's own message kept.
    @test startswith(reason, "slicing threw LLVMException in _extract! at Slicer.jl:")
    @test occursin("Attribute 'optnone' requires 'noinline'", reason)
    @test !occursin('\n', reason)

    @test Slicer.sliced(R1["plain"])
    @test !Slicer.errored(R1["plain"])
    @test !Slicer.sliced(R1["varargs_target"])
    @test !Slicer.errored(R1["varargs_target"])

    # Verdicts are cached. The error is not: cached, it would be served until
    # the module or SLICER_VERSION changed.
    key_dir = only(readdir(joinpath(cache, "slices"); join=true))
    @test isfile(joinpath(key_dir, "plain.json"))
    @test isfile(joinpath(key_dir, "varargs_target.json"))
    @test !isfile(joinpath(key_dir, "fails_verify.json"))
    @test !isfile(joinpath(key_dir, "fails_verify.ll"))

    # So the next call slices it again, while the others are served.
    R2 = Slicer.slice_library(ll; targets=targets, cache_dir=cache)
    @test Slicer.errored(R2["fails_verify"])
    @test R2["plain"].ir == R1["plain"].ir
    @test !isfile(joinpath(key_dir, "fails_verify.json"))

    @testset "an interrupt is not a slicing error" begin
        # Swallowed, Ctrl-C would cost one target its slice and the loop would
        # go on to the next. A method more specific than `_extract!(mod,
        # ::String)` wins dispatch for the clone and throws the interrupt;
        # `invokelatest` because it is newer than this testset.
        @eval Slicer function _extract!(mod::LLVM.Module, target_name::String)
            target_name == "plain" && throw(InterruptException())
            return invoke(_extract!, Tuple{Any,String}, mod, target_name)
        end
        injected = Base.invokelatest(which, Slicer._extract!, Tuple{Slicer.LLVM.Module,String})
        try
            @test_throws InterruptException Base.invokelatest(Slicer.slice_function, ll, "plain")
        finally
            Base.delete_method(injected)
        end
        @test Slicer.sliced(Base.invokelatest(Slicer.slice_function, ll, "plain"))
    end
end

@testset "Slicer: the slice cache keeps one module per libLLVM major" begin
    dir = mktempdir()
    ll = joinpath(dir, "prune_probe_abi.ll")
    cache = joinpath(dir, "cache")
    root = joinpath(cache, "slices")
    ir_a = "define i64 @plain(i64 %x) {\n  %r = add i64 %x, 1\n  ret i64 %r\n}\n"
    ir_b = "define i64 @plain(i64 %x) {\n  %r = add i64 %x, 2\n  ret i64 %r\n}\n"

    write(ll, ir_a)
    key_a = Slicer._slice_cache_key(read(ll))
    @test Slicer.sliced(Slicer.slice_function(ll, "plain"; cache_dir=cache))
    @test readdir(root) == [key_a]

    major = Base.libllvm_version.major
    same_major = "0123456789abcdef-v" * Slicer.SLICER_VERSION * "-llvm$major"
    old_version = "1123456789abcdef-v0-llvm$major"
    legacy = "fedcba9876543210-v3"          # written before the key had a major
    other_major = "aaaaaaaaaaaaaaaa-v" * Slicer.SLICER_VERSION * "-llvm$(major + 1)"
    foreign = "notes"
    for d in (same_major, old_version, legacy, other_major, foreign)
        mkpath(joinpath(root, d))
        write(joinpath(root, d, "plain.json"), "{}")
    end

    # The module is relinked: a new key replaces every key of this major.
    write(ll, ir_b)
    key_b = Slicer._slice_cache_key(read(ll))
    @test key_b != key_a
    r = Slicer.slice_function(ll, "plain"; cache_dir=cache)
    @test Slicer.sliced(r)
    @test occursin("add i64 %x, 2", r.ir)
    @test sort(readdir(root)) == sort([key_b, other_major, foreign])

    # A hit prunes nothing of its own and is still served from the cache.
    @test isfile(joinpath(root, key_b, "plain.json"))
    @test Slicer.slice_function(ll, "plain"; cache_dir=cache).ir == r.ir
    @test sort(readdir(root)) == sort([key_b, other_major, foreign])
end

const FIXTURE = joinpath(@__DIR__, "slice_test")
const TOML_PATH = joinpath(FIXTURE, "replibuild.toml")

RepliBuild.clean(TOML_PATH)
const LIB = RepliBuild.build(TOML_PATH)
const ABI_LL = joinpath(FIXTURE, "build", "slicetest_abi.ll")

# Slice declarations resolve against the .so via ORC process-symbol lookup.
Libdl.dlopen(LIB, Libdl.RTLD_NOW | Libdl.RTLD_GLOBAL)

const TARGETS = ["st_get_count", "st_bump", "st_apply", "st_call_op",
                 "st_guarded_div", "st_sum", "st_scaled", "st_table_at",
                 "st_sentinel", "st_is_sentinel"]
const CACHE_DIR = joinpath(FIXTURE, ".replibuild_cache")

const R = Slicer.slice_library(ABI_LL; targets=TARGETS, cache_dir=CACHE_DIR)

# llvmcall wrappers (module-IR form; entry = target symbol)
@eval t1_get_count()      = Base.llvmcall(($(R["st_get_count"].ir), "st_get_count"), Clong, Tuple{})
@eval t1_bump(d::Clong)   = Base.llvmcall(($(R["st_bump"].ir), "st_bump"), Clong, Tuple{Clong}, d)
@eval t1_apply(op::Cint, x::Clong) =
    Base.llvmcall(($(R["st_apply"].ir), "st_apply"), Clong, Tuple{Cint,Clong}, op, x)
@eval t1_call_op(x::Clong) =
    Base.llvmcall(($(R["st_call_op"].ir), "st_call_op"), Clong, Tuple{Clong}, x)
@eval t1_guarded_div(a::Clong, b::Clong) =
    Base.llvmcall(($(R["st_guarded_div"].ir), "st_guarded_div"), Clong, Tuple{Clong,Clong}, a, b)
@eval t1_scaled(x::Clong) =
    Base.llvmcall(($(R["st_scaled"].ir), "st_scaled"), Clong, Tuple{Clong}, x)
@eval t1_table_at(i::Cint) =
    Base.llvmcall(($(R["st_table_at"].ir), "st_table_at"), Clong, Tuple{Cint}, i)

@testset "Slicer (slicing M2)" begin

@test isfile(ABI_LL)

@testset "Structural invariants" begin
    # st_sum: variadic target. st_sentinel/st_is_sentinel: reach an
    # address-significant internal constant. Both classes refuse by design —
    # asserted in their own testsets below.
    REFUSED = ("st_sum", "st_sentinel", "st_is_sentinel")
    for name in TARGETS
        r = R[name]
        if name in REFUSED
            @test !Slicer.sliced(r)
        else
            @test Slicer.sliced(r)
            # the target, and the bodies of the library functions it calls,
            # each of those a local copy
            @test length(collect(eachmatch(r"^define "m, r.ir))) == 1 + r.n_embedded_fns
            @test length(collect(eachmatch(r"^define internal "m, r.ir))) == r.n_embedded_fns
            @test occursin("define", split(r.ir, "@$(name)(")[1])  # target is the define
            # a slice is small — kilobytes, not the library
            @test length(r.ir) < 100_000
        end
    end
end

@testset "Boundary policy" begin
    # Mutable static → declaration of the promoted name, no initializer
    r = R["st_get_count"]
    @test occursin("@__rb_slicetest_hidden_counter = external", r.ir)
    @test !occursin(r"global i64 \d", r.ir)  # no initializer anywhere
    @test r.n_declared_globals == 1
    @test r.n_declared_fns == 0
    @test r.n_embedded_constants == 0

    # Mutable fn-ptr slot declared in st_call_op's slice
    @test occursin("@__rb_slicetest_current_op = external", R["st_call_op"].ir)

    # st_apply: dispatch targets appear only as declarations (the promoted
    # names), never as definitions
    ra = R["st_apply"]
    for fn in ("op_double", "op_negate", "op_square")
        if occursin("__rb_slicetest_$fn", ra.ir)
            @test !occursin(Regex("^define .*@__rb_slicetest_$fn\\b", "m"), ra.ir)
        end
    end

    # Varargs target refused with the hazard recorded
    @test R["st_sum"].refusal !== nothing
    @test :target_varargs in R["st_sum"].hazards

    # setjmp family is a hazard, not a refusal
    @test Slicer.sliced(R["st_guarded_div"])
    @test :setjmp_family in R["st_guarded_div"].hazards
end

@testset "Address-significant internal constants are refused, not embedded" begin
    # Embedding is only sound when duplication is unobservable, which is
    # exactly what `unnamed_addr` asserts. ST_SENTINEL has its address
    # compared, so LLVM does NOT mark it — a second copy in the slice would
    # sit at a different address than the .so's and `st_is_sentinel` would
    # answer differently per tier. Same silent-divergence class as the cJSON
    # static, rotated from value identity onto address identity.
    ir = read(ABI_LL, String)
    @test occursin(r"^@ST_SENTINEL = internal constant"m, ir)          # no unnamed_addr
    @test occursin(r"^@OP_TABLE = internal unnamed_addr constant"m, ir) # the sound contrast

    for fn in ("st_sentinel", "st_is_sentinel")
        @test !Slicer.sliced(R[fn])
        @test occursin("ST_SENTINEL", R[fn].refusal)
        @test occursin("unnamed_addr", R[fn].refusal)
    end

    # The contrast still slices: OP_TABLE is address-insignificant, so
    # embedding it is sound and st_apply keeps its Tier-1 route.
    @test Slicer.sliced(R["st_apply"])
    @test occursin(r"^@OP_TABLE = internal unnamed_addr constant"m, R["st_apply"].ir)
end

@testset "Declared-symbol contract (M3 pre-flight input)" begin
    # `declares` is what the pre-flight dlsym-checks: exactly the names ORC
    # must resolve, intrinsics excluded (the backend lowers those).
    rg = R["st_get_count"]
    @test rg.declares == ["__rb_slicetest_hidden_counter"]
    @test !any(s -> startswith(s, "llvm."), R["st_apply"].declares)

    # Hidden-visibility callee: its body is in the slice, a local copy under
    # the PROMOTED name, so there is nothing to resolve for it. The bare
    # `st_hidden_scale` — which is not in the dynsym — appears nowhere.
    rs = R["st_scaled"]
    @test Slicer.sliced(rs)
    @test rs.n_embedded_fns == 1
    @test !("__rb_slicetest_st_hidden_scale" in rs.declares)
    @test !("st_hidden_scale" in rs.declares)
    @test occursin(Regex("^define internal .*@__rb_slicetest_st_hidden_scale\\(", "m"), rs.ir)
    @test !occursin(Regex("^define .*@st_hidden_scale\\b", "m"), rs.ir)
    # Asked without bodies (what an oversized slice falls back to), the slice
    # binds the promoted name by a declaration, as every slice did.
    lean = Slicer.slice_library(ABI_LL; targets=["st_scaled"], embed_callees=false)["st_scaled"]
    @test Slicer.sliced(lean) && lean.n_embedded_fns == 0
    @test "__rb_slicetest_st_hidden_scale" in lean.declares
    @test occursin("declare", lean.ir)
    @test !occursin(Regex("^define .*st_hidden_scale\\b", "m"), lean.ir)

    # Same for the hidden CONST table: bound by declare (not local linkage, so
    # the Slicer will not embed it), therefore it had to be promoted.
    rt = R["st_table_at"]
    @test Slicer.sliced(rt)
    @test "__rb_slicetest_ST_HIDDEN_TABLE" in rt.declares
    @test occursin("@__rb_slicetest_ST_HIDDEN_TABLE = external", rt.ir)
    @test !occursin("[4 x i64] [i64 2", rt.ir)   # declared, never embedded

    # Every declared symbol of every produced slice resolves through the same
    # lookup ORC uses. That lookup is process-wide: `dlsym(RTLD_DEFAULT, …)` on
    # ELF; Windows has neither, and the C_NULL arm walks the loaded modules
    # instead. On ELF this also means the pre-flight passes for this fixture.
    # On PE it does not for a slice that declares a C runtime symbol
    # (st_guarded_div's `_setjmp`, `longjmp`): GetProcAddress on the library's
    # handle sees only the DLL's own exports, not what it imports.
    for name in TARGETS
        Slicer.sliced(R[name]) || continue
        for sym in R[name].declares
            @test RepliBuild.Wrapper._symbol_resolves_via(C_NULL, sym)
        end
    end
end

@testset "Behavior + state coherence through llvmcall" begin
    # STATE IS RELATIVE TO WHATEVER RAN BEFORE, DELIBERATELY.
    #
    # This asserted absolute values and opened with `t1_get_count() == 0`
    # ("fresh process state"), which is false in-suite: devtests runs
    # test_static_promotion.jl (§7b) first, over this same fixture in this same
    # process, and its single-copy proof deliberately writes absolute values —
    # `unsafe_store!(counter_ptr, 100)` then `M.st_bump(3)` leaves the counter
    # at 103, and `st_set_op(2)` leaves the op slot at op_square. That cost 7
    # in-suite failures against 154/154 standalone, and read as a Tier-1
    # regression when nothing was wrong with the slices.
    #
    # The subject here is COHERENCE — that a Tier-1 slice and a Tier-3 ccall
    # address ONE datum — which is a statement about deltas and cross-tier
    # agreement, never about the starting value. Asserting it that way makes
    # the testset independent of every prior file rather than of one particular
    # prior file, so a future §7b' cannot break it either. §7b's writes are not
    # cleanup it forgot: absolute stores ARE its proof mechanism, so the
    # invariant belongs here.
    #
    # The opening assertion is strictly STRONGER than the `== 0` it replaces:
    # that one only checked Tier 1 against a constant, this one checks both
    # tiers against each other before a single delta is taken.
    base = ccall((:st_get_count, LIB), Clong, ())
    @test t1_get_count() == base

    # Tier-3 write / Tier-1 read
    @test ccall((:st_bump, LIB), Clong, (Clong,), 5) == base + 5
    @test t1_get_count() == base + 5

    # Tier-1 write / Tier-3 read — the cJSON divergence class, closed
    @test t1_bump(Clong(3)) == base + 8
    @test ccall((:st_get_count, LIB), Clong, ()) == base + 8

    # Symbol-level triangulation: dlsym pointer sees both tiers' writes
    h = Libdl.dlopen(LIB)
    counter_ptr = Ptr{Clong}(Libdl.dlsym(h, "__rb_slicetest_hidden_counter"))
    @test unsafe_load(counter_ptr) == base + 8

    # Dispatch through the const table (embedded or devirtualized — behavior is
    # the contract)
    @test t1_apply(Cint(0), Clong(21)) == 42
    @test t1_apply(Cint(1), Clong(21)) == -21
    @test t1_apply(Cint(2), Clong(9)) == 81

    # Mutable fn-ptr slot: Tier-3 writes the slot, Tier-1 dispatches through it.
    # Set it EXPLICITLY rather than reading the initializer — "default" is only
    # the default in a fresh process, and §7b leaves it at op_square. Setting it
    # is also the honest shape for what this checks: every one of these is a
    # Tier-3 write followed by a Tier-1 dispatch, including the first.
    ccall((:st_set_op, LIB), Cvoid, (Cint,), 0)  # → op_double
    @test t1_call_op(Clong(21)) == 42
    ccall((:st_set_op, LIB), Cvoid, (Cint,), 2)  # → op_square
    @test t1_call_op(Clong(9)) == 81
    ccall((:st_set_op, LIB), Cvoid, (Cint,), 0)
    @test t1_call_op(Clong(9)) == 18

    # setjmp/longjmp across the JIT boundary. The longjmp half runs only where a
    # setjmp slice may reach llvmcall at all. On Windows it ends the process
    # (STATUS_BAD_STACK), which is also why `allow_setjmp` is ignored there; see
    # `Wrapper._setjmp_slices_safe`. Tier 3's st_guarded_div is unaffected:
    # test_static_promotion calls it with (1, 0).
    @test t1_guarded_div(Clong(84), Clong(2)) == 42
    if RepliBuild.Wrapper._setjmp_slices_safe()
        @test t1_guarded_div(Clong(1), Clong(0)) == -1
    else
        @test_skip t1_guarded_div(Clong(1), Clong(0)) == -1
    end

    # Call into a de-hidden LUAI_FUNC through the JIT. Un-promoted, this call
    # does not fail — it hangs (ORC waits on a symbol that never arrives), so
    # reaching this assertion at all is the regression signal.
    @test t1_scaled(Clong(7)) == 22
    @test t1_scaled(Clong(0)) == 1
    @test ccall((:st_scaled, LIB), Clong, (Clong,), 7) == 22

    # Load from a de-hidden const table through the JIT — same table the .so
    # reads, bound by symbol rather than duplicated into the slice.
    @test [t1_table_at(Cint(i)) for i in 0:3] == [2, 3, 5, 7]
    @test ccall((:st_table_at, LIB), Clong, (Cint,), 2) == 5
end

@testset "Slice cache round-trip" begin
    # Files exist for produced slices; refusals cache metadata only
    key_dirs = readdir(joinpath(CACHE_DIR, "slices"), join=true)
    @test length(key_dirs) == 1
    cached = readdir(only(key_dirs))
    @test "st_get_count.ll" in cached
    @test "st_sum.json" in cached
    @test !("st_sum.ll" in cached)

    # Second call serves identical results from cache
    R2 = Slicer.slice_library(ABI_LL; targets=TARGETS, cache_dir=CACHE_DIR)
    for name in TARGETS
        @test Slicer.sliced(R2[name]) == Slicer.sliced(R[name])
        Slicer.sliced(R[name]) && @test R2[name].ir == R[name].ir
        @test R2[name].refusal == R[name].refusal
        @test R2[name].declares == R[name].declares   # pre-flight input survives
    end
end

@testset "M3 symbol pre-flight" begin
    preflight! = RepliBuild.Wrapper._tier1_preflight!

    # A slice whose declare list contains a symbol the process cannot resolve
    # must be dropped from the accepted set — not shipped to deadlock later.
    good = R["st_get_count"]
    bogus = Slicer.SliceResult("st_bogus", good.ir, Symbol[], nothing, 1, 0, 0,
                               ["__rb_slicetest_hidden_counter",
                                "__rb_slicetest_no_such_symbol"])
    results = Dict("st_get_count" => good, "st_bogus" => bogus)
    accepted = Set(["st_get_count", "st_bogus"])

    unresolved = @test_logs (:warn,) match_mode = :any preflight!(accepted, results, LIB)
    @test accepted == Set(["st_get_count"])
    @test unresolved["st_bogus"] == ["__rb_slicetest_no_such_symbol"]

    # An all-resolvable set passes untouched and logs nothing
    clean_accept = Set(["st_get_count"])
    @test isempty(@test_logs preflight!(clean_accept, results, LIB))
    @test clean_accept == Set(["st_get_count"])

    # An unloadable .so leaves every slice unverified → Tier 1 off wholesale
    dead = Set(["st_get_count"])
    @test_logs (:warn,) match_mode = :any preflight!(dead, results, "/nonexistent/libnope.so")
    @test isempty(dead)

    # The check is scoped to the library and its DT_NEEDED chain, NOT to
    # `dlsym(RTLD_DEFAULT, …)`. Resolving process-wide would verify a slice
    # against every library loaded in the wrap session — an earlier wrap, or
    # the previous `.so` after an edit — and those symbols do not exist in the
    # consumer's process, so the slice ships and deadlocks the JIT there.
    #
    # `jl_gc_collect` is a real, resolvable symbol in THIS process (libjulia)
    # that libslicetest.so does not supply. Process-wide it passes; scoped it
    # must not, and it must be reported as a stray rather than as missing.
    @test RepliBuild.Wrapper._symbol_resolves_via(C_NULL, "jl_gc_collect")
    stray = Slicer.SliceResult("st_stray", good.ir, Symbol[], nothing, 1, 0, 0,
                               ["__rb_slicetest_hidden_counter", "jl_gc_collect"])
    sr = Dict("st_stray" => stray)
    acc = Set(["st_stray"])
    u = @test_logs (:warn,) (:warn,) match_mode = :any preflight!(acc, sr, LIB)
    @test isempty(acc)
    @test u["st_stray"] == ["jl_gc_collect"]

    # And the pre-flight must not leave the library loaded: it opens
    # RTLD_LOCAL, so the symbols never enter the namespace
    # `dlsym(RTLD_DEFAULT, …)` searches, and it closes the handle when done.
    # An RTLD_GLOBAL load that is never closed is what contaminated later
    # wraps in the same session. Probe with a private COPY at a unique path —
    # this file's own top-level dlopen of LIB is RTLD_GLOBAL and would mask
    # the difference.
    lib2 = joinpath(mktempdir(), "libslicetest_preflight_probe.so")
    cp(LIB, lib2)
    @test !any(==(lib2), Libdl.dllist())
    acc2 = Set(["st_get_count"])
    @test isempty(@test_logs preflight!(acc2, Dict("st_get_count" => good), lib2))
    @test acc2 == Set(["st_get_count"])      # resolved through the handle …
    @test !any(==(lib2), Libdl.dllist())     # … and not left behind
end

end  # top-level testset

# ── Scale + fan-out, self-contained (src/slice_scale.c) ──────────────────────
#
# This was "Slicer: lua at scale" and read the RepliBuild-Hub lua build by
# absolute path. A core-engine test must not depend on which library version
# happens to be built in another repo: lua 5.5.1 made luaL_openlibs a macro, the
# plain symbol stopped existing, the slice was refused "function not found in
# module", and this file went red for a reason with nothing to do with slicing.
# Hub rebuilds are the integration test. This is the mechanic.
#
# What it keeps from the lua version — and states more sharply, because the
# fixture is ours and the numbers are therefore knowable:
#   * breadth: many targets sliced out of one module in one call
#   * DECLARATIONS-ONLY at fan-out: st_sc_hub reaches all 73 functions of the TU
#     through two layers, so reachability-following would emit the whole module;
#     one `define` plus `declare`s is the contract, and the size RATIO measures it
#   * live llvmcall against the same .so Tier 3 calls
# What it adds: an oracle independent of the other tier (the closed form), and a
# check that the call graph it claims to test actually survived -O2.

@testset "Slicer: scale + fan-out" begin
    leaves = ["st_sc_leaf_$(lpad(i, 2, '0'))" for i in 0:63]
    mids   = ["st_sc_mid_$k" for k in 0:7]
    scale_targets = vcat(["st_sc_hub"], mids, leaves)
    module_bytes = filesize(ABI_LL)

    # Live behaviour through llvmcall on the slices, against the RTLD_GLOBAL .so.
    # Closed form (slice_scale.c): leaf_i(v) = 3v + 100 + i, hub(v) = 192v + 8416.
    # Tier-1 vs Tier-3 agreement alone would only prove COHERENCE — both tiers can
    # be wrong together, which is the whole reason the eightbyte-coercion bugs went
    # unnoticed for so long. The algebra is the independent oracle.
    function runs_right(slices)
        hub = @eval v::Clong ->
            Base.llvmcall(($(slices["st_sc_hub"].ir), "st_sc_hub"), Clong, Tuple{Clong}, v)
        mid0 = @eval v::Clong ->
            Base.llvmcall(($(slices["st_sc_mid_0"].ir), "st_sc_mid_0"), Clong, Tuple{Clong}, v)
        for v in (Clong(0), Clong(1), Clong(-7), Clong(1000))
            @test Base.invokelatest(hub, v) == 192v + 8416
            @test Base.invokelatest(hub, v) == ccall((:st_sc_hub, LIB), Clong, (Clong,), v)
        end
        @test Base.invokelatest(mid0, Clong(2)) == sum(3 * 2 + 100 + i for i in 0:7)
        @test Base.invokelatest(mid0, Clong(2)) == ccall((:st_sc_mid_0, LIB), Clong, (Clong,), 2)
    end

    @testset "asked without bodies: declarations only, whatever the fan-out" begin
        # What a slice was before it took in the bodies of its callees, and what
        # one too large with them falls back to.
        SR = Slicer.slice_library(ABI_LL; targets=scale_targets, embed_callees=false)
        for t in scale_targets
            @test Slicer.sliced(SR[t])
            @test length(collect(eachmatch(r"^define "m, SR[t].ir))) == 1
        end

        # THE FAN-OUT MUST BE REAL, OR EVERYTHING BELOW IS VACUOUS. [link]
        # optimization_level is "2"; without `noinline` in slice_scale.c the leaves
        # fold into the mids and the mids into the hub, and a slice of an inlined-flat
        # hub would trivially satisfy "one define" while testing nothing. Assert the
        # edges survived, in the module and in the slice.
        hub_ir = SR["st_sc_hub"].ir
        @test all(m -> occursin(m, hub_ir), mids)          # hub still CALLS the mids
        for m in mids
            # …as declares of the library's `__rb_` alias for each (the mids are
            # public, and a public name resolves through the whole process), never
            # of the public name itself.
            @test occursin(Regex("^declare[^\n]*@__rb_slicetest_$m\\(", "m"), hub_ir)
            @test !occursin(Regex("@$m\\b"), hub_ir)
        end
        @test !occursin(r"^define[^\n]*@st_sc_mid_"m, hub_ir)        # …never bodies
        @test !occursin(r"^define[^\n]*@st_sc_leaf_"m, hub_ir)       # nor two layers down

        # The declarations-only property, quantified. The hub's transitive closure is
        # the whole TU, so a reachability slicer's output would be within a constant
        # factor of the module; declarations-only keeps it kilobytes.
        @test sizeof(hub_ir) * 20 < module_bytes
        @test sizeof(hub_ir) < 60_000

        runs_right(SR)
    end

    @testset "by default: the called bodies, as far as the budget goes" begin
        SR = Slicer.slice_library(ABI_LL; targets=scale_targets)
        for t in scale_targets
            r = SR[t]
            @test Slicer.sliced(r)
            @test length(collect(eachmatch(r"^define "m, r.ir))) == 1 + r.n_embedded_fns
            @test length(collect(eachmatch(r"^define internal "m, r.ir))) == r.n_embedded_fns
        end
        # A leaf calls nothing; a mid holds its eight leaves; the hub holds the
        # eight mids and, through them, all sixty-four leaves.
        @test all(l -> SR[l].n_embedded_fns == 0, leaves)
        @test all(m -> SR[m].n_embedded_fns == 8, mids)
        hub = SR["st_sc_hub"]
        @test hub.n_embedded_fns == 72
        @test isempty(hub.hazards)
        # No public name of the library is bound through the process: what a
        # kept body still reaches outside itself is declared by alias.
        @test !any(n -> startswith(n, "st_sc_"), hub.declares)
        # The slice is bounded by the budget, not by the library: this hub is
        # the whole translation unit and still well under the size the wrap
        # accepts (`[wrap.tier1] max_slice_kb`, 64 by default).
        @test sizeof(hub.ir) < 64 * 1024

        runs_right(SR)
    end
end
