# Subprocess probe for test_instantiate_live.jl: calls the functions of
# inst/text.hpp, whose types name std::string, through the wrapper. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_text.jl <wrapper_path>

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

check(p, what, got, want) = got == want || push!(p, "$what = $(repr(got)), expected $(repr(want))")

probe("string_parameter") do p
    check(p, "text_length(\"hello\")", M.inst_text_length("hello"), 5)
    check(p, "text_length(\"\")", M.inst_text_length(""), 0)
end
probe("string_return_of_a_template") do p
    check(p, "label<int>(7)", M.inst_label_int(7), "v7")
end
probe("string_return_of_a_member") do p
    t = Ref(M.Tag(12))
    # libstdc++ tags the member's symbol (`textB5cxx11`), and the tag is in
    # the Julia name there; libc++ has no tag.
    text = isdefined(M, :inst_Tag_text) ? M.inst_Tag_text : M.inst_Tag_text_abi_cxx11
    check(p, "Tag{12}.text()", text(t), "tag12")
end
println("PROBE_DONE")
