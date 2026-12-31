# Child of test_no_layout_storage_live.jl: loads one wrapper and calls it. One line
# per case, PROBE <name>: PASS|FAIL …, then PROBE_DONE.
#   julia probe.jl <c|cpp> <wrapper.jl>
import RepliBuild
const LANG = ARGS[1]
include(ARGS[2])
const M = LANG == "c" ? Nolayoutc : Nolayoutcpp
const T = M.sockaddr_storage
const GET = LANG == "c" ? (M.name_get,) : (M.name_get, M.name_get_t)       # `struct sockaddr *`
const RAW = LANG == "c" ? (M.name_raw,) : (M.name_raw, M.name_raw_t)       # `void *`

function probe(f, name)
    v = try
        r = f()
        r === true ? "PASS" : "FAIL $(repr(r))"
    catch e
        "FAIL " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: $v")
    flush(stdout)
end
same(got, want) = got == want ? true : (got, want)

struct Own; n::Cint; at::T; end           # a caller's own struct holding one

# What reached C, or was not an `ArgumentError` naming the size: must be empty.
function reached(fs, storages)
    bad = String[]
    for (n, x) in storages, f in fs
        before = M.calls()
        e = try f(80, x); nothing catch e; e end
        M.calls() == before || push!(bad, "$n at $f reached C")
        e isa ArgumentError && occursin("128 bytes in C", e.msg) || push!(bad, "$n at $f: $(typeof(e))")
    end
    return isempty(bad) ? true : bad
end
const STORAGES = ["Vector" => Vector{T}(undef, 1), "Matrix" => Matrix{T}(undef, 1, 1), "Memory" => Memory{T}(undef, 1),
                  "similar" => similar(Vector{T}(undef, 0), 1), "view" => view(Vector{T}(undef, 2), 1:1),
                  "Vector of a tuple" => Vector{Tuple{Cint, T}}(undef, 1)]

probe("the_type_has_no_layout") do
    same((T <: RepliBuild.NoLayout.Record, M.struct_size(:sockaddr_storage), sizeof(Vector{T}(undef, 1))), (true, 128, 0))
end
probe("an_array_at_another_pointer") do
    reached(GET, STORAGES)
end
probe("any_storage_at_void") do
    reached(RAW, vcat(STORAGES, ["Ref(v, 1)" => Ref(Vector{T}(undef, 1), 1),
        "RefValue" => Base.RefValue{T}(), "Ref of a tuple" => Ref{Tuple{T}}()]))
end
if LANG == "cpp"
    probe("a_struct_of_the_caller_s_at_a_thunk") do
        r = reached((M.name_raw_t,), ["Ref" => Ref{Own}(), "Vector" => Vector{Own}(undef, 1)])
        r === true ? reached((M.name_get_t,), ["Vector" => Vector{Own}(undef, 1)]) : r
    end
end
# What a caller really has, by the manual's spelling, and what C wrote there.
probe("real_storage_is_filled") do
    out = map((GET..., RAW...)) do f
        buf = zeros(UInt8, M.struct_size(:sockaddr_storage))
        n = GC.@preserve buf f(8080, Ptr{T}(pointer(buf)))
        (n, reinterpret(UInt16, buf)[1], ntoh(reinterpret(UInt16, buf)[2]), ntoh(reinterpret(UInt32, buf)[2]), sum(buf[17:end]))
    end
    same(unique(out), [(16, 2, 8080, 0x7f000001, 0)])
end
probe("what_passed_passes") do
    out = map(RAW) do f
        b = zeros(UInt8, 16); v = Vector{NTuple{16, UInt8}}(undef, 1); r = Ref(ntuple(_ -> 0x00, 16)); a = Vector{M.sockaddr}(undef, 1)
        foreach(x -> f(9, x), (b, v, r, a))
        (b[4], v[1][4], r[][4], a[1].sa_family)
    end
    s = map(GET) do f
        r = Ref(M.sockaddr()); v = Vector{M.sockaddr}(undef, 2)
        f(9, r); f(9, v); f(9, view(v, 2:2))
        (r[].sa_family, r[].sa_data[2], v[1].sa_data[2], v[2].sa_data[2])
    end
    same((unique(out), unique(s)), ([(9, 9, 9, 2)], [(2, 9, 9, 9)]))
end
println("PROBE_DONE")
