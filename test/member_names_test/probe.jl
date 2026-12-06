# Subprocess probe for test_member_offset_names_live.jl: loads a wrapper of
# test/member_names_test and asks `member_offset` about every field of `S`,
# by the field's name and by the C spelling, and reads a member through a
# pointer the library returned. Prints one "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper>

wrapper = ARGS[1]

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(unique(p)[1:min(end, 6)], "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
end

# A module that fails to load ends the probe here, with no PROBE_DONE.
const G = include(wrapper)

probe("field_names_give_field_offsets") do p
    checked = 0
    for (i, f) in enumerate(fieldnames(G.S))
        startswith(string(f), "_pad") && continue
        got = try G.member_offset(:S, f) catch e; sprint(showerror, e) end
        got == Int(fieldoffset(G.S, i)) || push!(p, "member_offset(:S, :$f) = $(repr(got)), fieldoffset $(fieldoffset(G.S, i))")
        checked += 1
    end
    checked == 4 || push!(p, "checked $checked fields of $(fieldnames(G.S))")
    for f in (:type_, :end_, :function_)
        f in fieldnames(G.S) || push!(p, "no field $f in $(fieldnames(G.S))")
    end
end

probe("c_spellings_still_answer") do p
    for (c, f) in ((:type, :type_), (:end, :end_), (:function, :function_))
        a = try G.member_offset(:S, c) catch e; sprint(showerror, e) end
        b = try G.member_offset(:S, f) catch e; sprint(showerror, e) end
        a == b || push!(p, "$c -> $(repr(a)), $f -> $(repr(b))")
    end
end

probe("error_lists_the_fields") do p
    msg = try G.member_offset(:S, :nope); "" catch e; sprint(showerror, e) end
    listed = sort(split(last(split(msg, "Members: ")), ", "))
    listed == ["end_", "function_", "plain", "type_"] || push!(p, "listed $(repr(listed))")
end

probe("read_through_a_pointer") do p
    s = Ptr{UInt8}(G.s_get())
    unsafe_load(Ptr{Cint}(s + G.member_offset(:S, :type_))) == 7 || push!(p, "type_")
    unsafe_load(Ptr{Cdouble}(s + G.member_offset(:S, :end_))) == 2.5 || push!(p, "end_")
    unsafe_load(Ptr{UInt8}(s + G.member_offset(:S, :function_))) == UInt8('x') || push!(p, "function_")
    unsafe_load(Ptr{Cint}(s + G.member_offset(:S, :plain))) == 9 || push!(p, "plain")
    v = unsafe_load(G.s_get())
    (v.type_, v.end_, v.plain) == (7, 2.5, 9) || push!(p, "unsafe_load gave $(repr(v))")
end

probe("union_keeps_its_c_spelling") do p
    G.member_offset(:U, :type) == 0 || push!(p, "member_offset(:U, :type)")
    haskey(G.STRUCT_OFFSETS[:U], :type_) && push!(p, "U has a key type_")
end

println("PROBE_DONE")
