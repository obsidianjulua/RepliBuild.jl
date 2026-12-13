# Subprocess probe for test_abi_tagged_inline_methods_live.jl: calls the
# inline member functions whose symbols carry an ABI tag, which the build's
# forced unit defined, on objects the class's own constructor made, and checks
# each against the library's own readers of the private state. In a child so
# a wrong binding cannot take the suite down. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_abi_tag.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
end

check(p, what, got, want) = got == want || push!(p, "$what = $(repr(got)), want $(repr(want))")

# A Label made by its own constructor (`new`), and what the library stores.
const L = M.ManagedLabel("yaml")
const RAW = M.at_label_raw_abi_cxx11(L)

probe("library_reader") do p
    check(p, "label_raw", RAW, "yaml")
end

probe("tagged_by_reference_and_value") do p
    check(p, "text()", M.at_Label_text_abi_cxx11(L), RAW)
    check(p, "upper()", M.at_Label_upper_abi_cxx11(L), uppercase(RAW))
end

probe("tagged_default_argument") do p
    check(p, "pad(6)", M.at_Label_pad_abi_cxx11(L, 6), RAW * "..")
    check(p, "pad(6, '-')", M.at_Label_pad_abi_cxx11(L, 6, Cchar('-')), RAW * "--")
end

probe("tagged_static_default_argument") do p
    check(p, "repeat('x')", M.at_Label_repeat_abi_cxx11(Cchar('x')), "xxx")
    check(p, "repeat('x', 2)", M.at_Label_repeat_abi_cxx11(Cchar('x'), 2), "xx")
end

probe("tagged_operator") do p
    check(p, "operator()(2)", M.at_Label_operatorcall(L, 2), RAW[1:2])
    # The operator's old shared name stays bound.
    check(p, "operator alias", M.at_Label_operator(L, 3), RAW[1:3])
end

probe("explicit_tag_and_control") do p
    check(p, "version()", M.at_Label_version_abi_v2(L), 2)
    check(p, "length()", M.at_Label_length(L), length(RAW))
end

probe("tagged_class") do p
    t = M.ManagedTagged(5)
    check(p, "tagged_raw", M.at_tagged_raw(t), 5)
    check(p, "get()", M.at_Tagged_abi_t1_get(t), 5)
    check(p, "add()", M.at_Tagged_abi_t1_add(t), 6)
    check(p, "add(3)", M.at_Tagged_abi_t1_add(t, 3), 8)
    check(p, "note()", M.at_Tagged_abi_t1_note_abi_cxx11(t), "n")
    RepliBuild.release!(t)
end

RepliBuild.release!(L)
println("PROBE_DONE")
