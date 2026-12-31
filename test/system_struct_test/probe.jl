# Child of test_pointee_records_live.jl: loads one wrapper and calls it. One line
# per case, PROBE <name>: PASS|FAIL …, then PROBE_DONE.
#   julia probe.jl <c|cpp> <wrapper.jl>
const LANG = ARGS[1]
include(ARGS[2])
const M = LANG == "c" ? Sysstructc : Sysstructcpp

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
refused(f) = try f(); "no error" catch e; e isa ArgumentError ? true : e end
# Every way to ask Julia for storage of a `T` it has no layout of, up to the call.
function all_refused(T, call)
    bad = String[]
    for (n, f) in ("T()" => () -> call(Ref(T())), "Ref{T}()" => () -> call(Ref{T}()), "zeros" => () -> call(zeros(T, 1)),
                   "Vector" => () -> call(Vector{T}(undef, 1)), "RefValue" => () -> call(Base.RefValue{T}()))
        r = try f(); "no error" catch e; e isa ArgumentError || e isa MethodError ? nothing : e end
        r === nothing || push!(bad, "$n: $r")
    end
    return isempty(bad) ? true : bad
end

const P = LANG == "c" ? "" : "sys_"
fn(n) = getfield(M, Symbol(P, n))
const LOOPBACK = hton(0x7f000001)

probe("ref_of_a_struct") do
    r = Ref(M.sockaddr_in())
    n = fn("addr_make")(8080, r)
    same((n, sizeof(r), r[].sin_family, ntoh(r[].sin_port), fn("addr_port")(r)), (16, 16, 2, 8080, 8080))
end
probe("every_storage") do
    T = M.sockaddr_in
    a = Ref{T}(); b = Vector{T}(undef, 3); c = Ref(b, 3); d = zeros(UInt8, 16)
    for (i, x) in enumerate((a, b, c))
        fn("addr_make")(i, x) == 16 || return i
    end
    GC.@preserve d fn("addr_make")(4, Ptr{T}(pointer(d)))
    same((a[].sin_port, b[1].sin_port, b[3].sin_port, reinterpret(UInt16, d)[2]), hton.((0x0001, 0x0002, 0x0003, 0x0004)))
end
# What corrupted the heap: the objects C wrote over were the collector's.
probe("the_heap_is_whole") do
    refs = [Ref(M.sockaddr_in()) for _ in 1:2000]
    foreach(r -> fn("addr_make")(80, r), refs)
    GC.gc(); GC.gc()
    same(count(r -> ntoh(r[].sin_port) == 80, refs), 2000)
end
probe("a_held_struct_keeps_its_shape") do
    T = LANG == "c" ? M.conn : M.Conn
    r = Ref(T())
    fn("conn_open")(r)
    off = M.member_offset(nameof(T), :peer)
    peer = GC.@preserve r unsafe_load(Ptr{M.sockaddr_in}(Base.unsafe_convert(Ptr{T}, r)) + off)
    # C: the bytes it was. C++: a field of bytes, as it was.
    shape = LANG == "c" ? fieldnames(T) == (:_data,) : fieldtype(T, :peer) === NTuple{16, UInt8}
    same((sizeof(T), r[].fd, ntoh(peer.sin_port), shape), (20, 3, 99, true))
end
probe("timespec") do
    r = Ref(M.timespec()); fn("span_of")(2.0, r)
    same(r[].tv_sec, 2)
end

if LANG == "c"
    probe("values_are_c_s") do
        r = Ref(M.sockaddr_in()); M.addr_make(80, r)
        r6 = Ref(M.sockaddr_in6()); n6 = M.addr6_loopback(r6)
        t = Ref(M.tm()); M.broken_down(86400 * 365, t)
        same((r[].sin_addr.s_addr, r[].sin_zero[1], n6, sizeof(r6), r6[].sin6_family, t[].tm_year, t[].tm_mday, t[].tm_wday),
             (LOOPBACK, 0xab, 28, 28, 10, 71, 1, 5))
    end
    probe("an_opaque_position_takes_what_it_took") do
        r = Ref(M.sockaddr_in()); M.addr_make(80, r)
        b = zeros(UInt8, 16); b[1] = 0x02
        x = GC.@preserve r M.addr_family(Base.unsafe_convert(Ptr{Cvoid}, r))
        same((x, M.addr_family(b), M.is_stdout(C_NULL)), (2, 2, 0))
    end
    probe("a_system_union") do
        m = Ref(M.pthread_mutex_t())
        out = (sizeof(m), M.lock_init(m), M.lock_try(m), M.lock_try(m), M.lock_release(m), M.lock_try(m))
        v = Vector{M.pthread_mutex_t}(undef, 2)
        same((out..., sizeof(v), M.lock_init(v)), (M.lock_size(), 0, 0, Base.Libc.EBUSY, 0, 0, 80, 0))
    end
    probe("struct_stat_beside_stat") do
        s = Ref(M.stat())
        rc = M.stat_("twelve bytes", s)
        same((rc, sizeof(s), s[].st_size, s[].st_mtim.tv_sec, s[].st_mtim isa M.timespec), (0, M.stat_size(), 12, 77, true))
    end
    probe("declared_only") do
        p = M.ctx_get()
        r = all_refused(M.ctx, M.ctx_id)
        r === true || return r
        same((M.ctx_id(p), M.ctx_id(C_NULL), p isa Ptr{M.ctx}), (41, -1, true))
    end
    probe("handed_out_only_has_its_size") do
        r = all_refused(M.itimerspec, x -> ccall(:abs, Cint, (Ptr{M.itimerspec},), x))
        r === true || return r
        p = Ref(Ptr{M.itimerspec}(C_NULL)); M.timer_get(p)
        same((M.struct_size(:itimerspec), unsafe_load(Ptr{Clong}(p[]), 3)), (32, 4))
    end
else
    probe("a_std_class_behind_a_pointer") do
        T = first(getfield(M, n) for n in names(M; all = true) if startswith(string(n), "optional_int"))
        for f in (M.sys_digit, M.sys_digit_plain)
            r = all_refused(T, x -> f('7' % Int, x))
            r === true || return (f, r)
        end
        n = M.struct_size(nameof(T))
        got = map((M.sys_digit, M.sys_digit_plain)) do f
            buf = zeros(UInt8, n)
            ok = GC.@preserve buf f('7' % Int, Ptr{T}(pointer(buf)))
            (ok, reinterpret(Int32, buf)[1], buf[5])
        end
        same((n, got...), (8, (true, 7, 1), (true, 7, 1)))
    end
    probe("a_tag_is_a_value") do
        same((M.sys_tag_value(M.nothrow_t(), 1), M.sys_tag_pointer(Ref(M.nothrow_t()), 1)), (2, 3))
    end
end
println("PROBE_DONE")
