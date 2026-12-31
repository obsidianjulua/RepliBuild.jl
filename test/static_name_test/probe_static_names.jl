# Child of test_static_shares_export_live.jl: ARGS = wrapper, "c" or "cpp".
# Every wanted value is the library's own, through a call with the signature
# the source gives the exported function.
import RepliBuild
include(ARGS[1])
const M = getfield(Main, Symbol(splitext(basename(ARGS[1]))[1]))
const L = M.LIBRARY_PATH

function probe(name, got, want, literal)
    g = try got() catch e; first(split(sprint(showerror, e), '\n')) end
    w = want()
    println("PROBE ", name, ": ", isequal(g, w) && isequal(w, literal) ? "PASS" :
            "FAIL got $(repr(g)), C gives $(repr(w)), the source says $(repr(literal))")
end

if ARGS[2] == "c"
    probe("exported_first", () -> M.sn_first(1.5, 2, 0.25),
          () -> @ccall(L.sn_first(1.5::Cdouble, 2::Cint, 0.25::Cdouble)::Cdouble), 3.25)
    probe("exported_middle", () -> M.sn_middle(3),
          () -> @ccall(L.sn_middle(3::Cdouble)::Cdouble), 1.5)
    probe("exported_last", () -> M.sn_last(1.5, 0.25),
          () -> @ccall(L.sn_last(1.5::Cdouble, 0.25::Cdouble)::Cdouble), 1.25)
    probe("exported_returns_nothing", () -> (r = Ref(0.0); (M.sn_store(r, 3.0), r[])),
          () -> (r = Ref(0.0); (@ccall(L.sn_store(r::Ptr{Cdouble}, 3.0::Cdouble)::Cvoid), r[])), (nothing, 1.5))
    probe("static_returns_nothing", () -> M.sn_count(4, 2),
          () -> @ccall(L.sn_count(4::Cint, 2::Cint)::Cint), Cint(42))
    probe("callers_of_the_statics",
          () -> (M.sn_use_first("AB", 2), M.sn_use_second(4), M.sn_use_third("A", 1.5)),
          () -> (@ccall(L.sn_use_first("AB"::Cstring, 2::Clong)::Clong), @ccall(L.sn_use_second(4::Cint)::Cint),
                 @ccall(L.sn_use_third("A"::Cstring, 1.5f0::Cfloat)::Clong)), (75, 26, 136))
else
    probe("c_file_exported", () -> M.sx_scale(1.5, 2, 0.25),
          () -> @ccall(L.sx_scale(1.5::Cdouble, 2::Cint, 0.25::Cdouble)::Cdouble), 3.25)
    probe("c_linkage_beside_a_static", () -> M.sx_linked(3.0),
          () -> @ccall(L.sx_linked(3.0::Cdouble)::Cdouble), 9.0)
    probe("c_linkage_beside_a_local_types_member", () -> M.sx_member(3.0),
          () -> @ccall(L.sx_member(3.0::Cdouble)::Cdouble), 0.375)
    probe("cpp_beside_a_static", () -> M.sx_half(3.0),
          () -> @ccall(L._Z7sx_halfd(3.0::Cdouble)::Cdouble), 1.5)
    probe("cpp_beside_an_anonymous_namespace", () -> M.sx_quarter(3.0),
          () -> @ccall(L._Z10sx_quarterd(3.0::Cdouble)::Cdouble), 0.75)
end
println("PROBE_DONE")
