# Subprocess probe for test_declared_enum_members_live.jl. Every call here
# crosses a record by value through a thunk, and a wrong layout or class reads
# the wrong bytes or registers, so this runs in a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 400)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = got == want || push!(p, "$what: got $got, want $want")

# The member is the integer the enum is: a field of that width, no enum type.
probe("fields_are_integers") do p
    check(p, "Spec.conv", fieldtype(M.Spec, :conv), UInt8)
    check(p, "WideSpec.w", sizeof(fieldtype(M.WideSpec, :w)), 8)
    check(p, "Packs.s", fieldtype(M.Packs, :s) <: NTuple{3, <:Integer} && sizeof(fieldtype(M.Packs, :s)) == 6, true)
    check(p, "sizes", (sizeof(M.Spec), sizeof(M.WideSpec), sizeof(M.Packs)), (8, 16, 12))
end

# Spec { Conv conv; int width; }: INTEGER
probe("spec_return") do p
    s = M.de_make_spec(200, 7)
    check(p, "conv", s.conv, 0xc8)
    check(p, "width", s.width, 7)
end
probe("spec_by_value") do p
    s = M.Spec(0x2a, (0x00, 0x00, 0x00), Cint(-9))
    check(p, "width_of", M.de_width_of(s), -9)
    check(p, "conv_of", M.de_conv_of(s), 42)
    b = M.de_bump_spec(s, 3)
    check(p, "bumped", (b.conv, b.width), (0x2d, Cint(-27)))
end

# WideSpec { Wide w; double scale; }: INTEGER, SSE
probe("wide_return") do p
    w = M.de_make_wide(-5, 2.5)
    check(p, "w", reinterpret(Int64, w.w), -5)
    check(p, "scale", w.scale, 2.5)
end
probe("wide_by_value") do p
    w = M.WideSpec(fieldtype(M.WideSpec, :w)(0x0123456789abcdef), 0.75)
    check(p, "wide_of", M.de_wide_of(w), 0x0123456789abcdef)
    check(p, "scale_of", M.de_scale_of(w), 0.75)
end

# Packs { Small s[3]; float f; }: an array of them beside a float
probe("packs_return") do p
    k = M.de_make_packs(1, 2, 3, 4.5f0)
    check(p, "s", Int.(k.s), (1, 2, 3))
    check(p, "f", k.f, 4.5f0)
end
probe("packs_by_value") do p
    T = fieldtype(M.Packs, :s)
    k = M.de_make_packs(0, 0, 0, 0f0)
    k = M.Packs(T((7, 8, 9)), k._pad_0, 60.0f0)
    check(p, "packs_sum", M.de_packs_sum(k), 7 + 80 + 900 + 60)
end

println("PROBE_DONE")
