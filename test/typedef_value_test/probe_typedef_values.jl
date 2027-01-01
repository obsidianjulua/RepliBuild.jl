# Subprocess probe for test_typedef_values_live.jl: the typedef names of
# numbers and pointers of typedef_value_test, used where a C program uses them
# and compared to what C says.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_typedef_values.jl <wrapper_path> <c|cpp>

using RepliBuild

wrapper, language = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", replace(verdict, '\n' => ' '))
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
is(p, n, T) = check(p, "$n === $T", isdefined(M, n) && getfield(M, n) === T, true)

probe("out_parameter") do p
    is(p, :my_thread_t, Culong)
    t = Ref{M.my_thread_t}(0)
    check(p, "start", M.start(t, M.my_file(1)), Int32(0))
    check(p, "what start wrote", t[], Culong(8))
    check(p, "next_thread", M.next_thread(t[]), Culong(9))
end

probe("integers") do p
    is(p, :my_file, Cint)
    is(p, :my_other_file, Cint)
    is(p, :my_fixed, Cint)
    is(p, :my_port, Cushort)
    is(p, :my_id, UInt32)
    is(p, :my_len, Csize_t)
    is(p, :my_byte, UInt8)
    check(p, "file_add", M.file_add(M.my_file(1), M.my_other_file(2), M.my_fixed(3)), Int32(6))
    check(p, "port_next", M.port_next(M.my_port(7)), UInt16(8))
    check(p, "id_next", M.id_next(M.my_id(7)), UInt32(8))
    check(p, "len_next", M.len_next(M.my_len(7)), Csize_t(8))
    check(p, "byte_neg", M.byte_neg(M.my_byte(1)), 0xff)
end

probe("reals_bool_char") do p
    is(p, :my_real, Cdouble)
    is(p, :my_small, Cfloat)
    is(p, :my_flag, Bool)
    is(p, :my_char, Cchar)
    check(p, "real_half", M.real_half(M.my_real(3)), 1.5)
    check(p, "small_half", M.small_half(M.my_small(3)), 1.5f0)
    check(p, "flag_not", M.flag_not(M.my_flag(true)) == false, true)
    check(p, "char_neg", M.char_neg(M.my_char(5)) % Cchar, Cchar(-5))
end

probe("sizes") do p
    for (i, n) in enumerate((:my_thread_t, :my_file, :my_port, :my_len, :my_real, :my_small, :my_flag, :my_char, :tick_ptr))
        check(p, "sizeof($n)", sizeof(getfield(M, n)), Int(M.size_of(i - 1)))
    end
end

probe("pointers") do p
    is(p, :tick_ptr, Ptr{M.tick})
    is(p, :tick_view, Ptr{M.tick})
    is(p, :my_handle, Ptr{M.ghost})
    is(p, :my_any, Ptr{Cvoid})
    is(p, :my_text, Ptr{UInt8})
    is(p, :my_files, Ptr{Cint})
    is(p, :level_ptr, Ptr{M.level})
    h = Ref{M.my_handle}(C_NULL)
    check(p, "ghost_open", M.ghost_open(h), Int32(0))
    check(p, "ghost_id", M.ghost_id(h[]), Int32(1))
    r = Ref(M.tick(3, 0.5))
    GC.@preserve r begin
        t = M.tick_ptr(Base.unsafe_convert(Ptr{Cvoid}, r))
        check(p, "tick_sum", M.tick_sum(t), 3.5)
        check(p, "tick_look", M.tick_look(t), 300.5)
    end
    l = Ref(M.LEVEL_LOW)
    M.level_set(l)
    check(p, "level_set", l[], M.LEVEL_HIGH)
    check(p, "files_sum", M.files_sum(M.my_file[1, 2, 3], 3), Int32(6))
    check(p, "text_len", M.text_len("four"), Int32(4))
end

probe("not_values") do p
    for n in (:my_callback, :my_function, :my_three, :my_nothing, :pthread_t, :size_t, :uint32_t)
        check(p, "$n is bound", isdefined(M, n), false)
    end
    f = @cfunction(x -> x * Int32(2), Cint, (Cint,))
    check(p, "call_it", M.call_it(f, 4), Int32(8))
end

probe("names_with_two_meanings") do p
    for n in (:side_t, :mixed_t, :either_ptr)
        check(p, "$n is bound", isdefined(M, n), false)
    end
    is(p, :same_t, Clonglong)                       # long and long long
    check(p, "taken(1)", M.taken(1), Int32(2))
    check(p, "LEVEL_TOP", M.top_get(M.LEVEL_TOP), Int32(3))
    check(p, "Dict", M.Dict === Base.Dict, true)
    check(p, "Float64", M.Float64 === Base.Float64, true)
    check(p, "dict_in", M.dict_in(1), Int32(2))
    check(p, "f64", M.f64(1.5), 2.5)
end

language == "cpp" && probe("cpp_namespace") do p
    is(p, :Scalar, Cdouble)
    check(p, "Real", M.Real === Base.Real, true)
    is(p, :Index, Cint)
    is(p, :ShapePtr, Ptr{M.Shape})
    for n in (:Id, :Area, :RealRef)
        check(p, "$n is bound", isdefined(M, n), false)
    end
    check(p, "twice", M.geo_twice(M.Scalar(1.5)), 3.0)
    check(p, "next", M.geo_next(M.Index(1)), Int32(2))
end

println("PROBE_DONE")
