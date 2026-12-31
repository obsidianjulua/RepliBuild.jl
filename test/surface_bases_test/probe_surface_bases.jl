# Child probe of test_surface_bases_live.jl: calls the wrapper given as ARGS[1].
using RepliBuild
include(ARGS[1])
const M = SurfaceBases
function case(f, name)
    try
        r = Base.invokelatest(f)
        println("PROBE $name: ", r === true ? "PASS" : "FAIL got $(repr(r))")
    catch e
        println("PROBE $name: FAIL ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
    end
    flush(stdout)
end
same(got, want) = got == want ? true : got

case("item_fields") do; same((fieldnames(M.Item), sizeof(M.Item)), ((:w, :n), 16)); end
case("item_returned") do; i = M.sfb_make_item(1.5, 2); same((i.w, i.n), (1.5, 2)); end
case("item_by_value") do; same(M.sfb_item_total(M.sfb_make_item(1.5, 2)), 201.5); end
case("item_by_reference") do; same(M.sfb_item_total_ref(Ref(M.sfb_make_item(1.5, 2))), 201.5); end
case("item_made_in_julia") do; same(M.sfb_item_total(M.Item(2.5, 3)), 302.5); end
case("leaf_chain") do
    l = M.sfb_make_leaf(1, 2, 3, 4)
    same((l.root, l.mid, l.leaf, M.sfb_leaf_total(l)), (1, (2, 3), 4, 4321))
end
case("tagged_by_value") do
    t = reinterpret(M.Tagged, (1f0, 2f0, 3f0, 4f0, Int64(5), Int64(0)))
    same(M.sfb_tagged_total(1, 2, 3, 4, 5, 6, 7, t), 54321.0)
end
case("virtual_base") do
    same(unsafe_load(M.VDerived_as_VBase(M.sfb_shared_vderived())).vb, 3)
end
case("vector_of_template") do
    v = M.sfb_points(3)
    same((eltype(v) === M.Pt_long, [(p.x, p.y) for p in v], M.sfb_points_total(v), M.sfb_points_total([M.Pt_long(7, 1)])),
         (true, [(0, 0), (1, 2), (2, 4)], 63, 17))
end
case("smart_pointer_member") do
    same(unsafe_load(RepliBuild.member(M.sfb_shared_box(), :held)).h, 9)
end
case("unused_dropped") do; same((isdefined(M, :Unused), M.sfb_touch()), (false, 1)); end
println("PROBE_DONE")
