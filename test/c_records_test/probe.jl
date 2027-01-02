# Subprocess probe for test_c_records_live.jl: uses each type `[types] records`
# asked for as storage the C library fills. ARGS: the wrapper.
include(ARGS[1])
const M = Crec

function probe(f, name)
    said = try
        f() === true ? "PASS" : "FAIL"
    catch e
        "FAIL " * first(split(sprint(showerror, e), '\n'))
    end
    println("PROBE $name: $said")
end

address(r) = Ptr{Cvoid}(Base.unsafe_convert(Ptr{eltype(r)}, r))

probe("union_storage") do
    r = Ref(M.any_req())
    GC.@preserve r begin
        n = M.req_fill(address(r), 1)
        small = (n, M.get_any_req_kind(r[]), M.get_any_req_a(r[]).a)
        n = M.req_fill(address(r), 2)
        small == (8, 1, 77) && n == sizeof(M.any_req) && M.get_any_req_kind(r[]) == 2 &&
            M.get_any_req_b(r[]).b == (0.5, 1.5, 2.5, 3.5, 4.5) && M.req_sum(address(r)) == 12.5
    end
end
probe("typedef_name") do
    M.any_req_t === M.any_req && M.crec_port === Cushort
end
probe("struct_without_tag") do
    r = Ref(M.slots_t())
    GC.@preserve r begin
        M.slots_fill(address(r)) == sizeof(M.slots_t) && r[].tag == -2 && r[].list == (10, 20, 30)
    end
end
probe("enum") do
    Integer(M.CREC_SLOW) == 3 && M.crec_mode(9) == M.CREC_FAST
end
probe("system_struct") do
    r = Ref(M.sockaddr_storage())
    GC.@preserve r begin
        n = M.addr_fill(address(r), 8080)
        port = unsafe_load(Ptr{UInt8}(address(r)), 3) * 256 + unsafe_load(Ptr{UInt8}(address(r)), 4)
        n == 16 && sizeof(M.sockaddr_storage) == 128 && r[].ss_family == 2 && port == 8080
    end
end
println("PROBE_DONE")
