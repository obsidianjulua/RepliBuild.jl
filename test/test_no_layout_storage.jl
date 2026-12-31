# =============================================================================
# Storage of a type with no layout, at any pointer (2026-12-31)
#
# A `RepliBuild.NoLayout.Record` has no bytes, so a `Vector` of one is an address
# with nothing behind it. An array converts to a pointer of ANY type, and it was
# refused only at a pointer to its own: at a `struct sockaddr *`, C wrote over
# other Julia memory with no error (the Hub's libuv).
#
# Every kind of storage against every kind of pointer position, for a `ccall`'s
# conversion and for a thunk's (`JITManager.pointer_arg`), and what passes as it
# did. No compiler; test_no_layout_storage_live.jl calls a library.
# =============================================================================

using Test
using RepliBuild
using InteractiveUtils: code_llvm

const _NLS_N = RepliBuild.NoLayout
const _NLS_J = RepliBuild.JITManager

struct _NLSAddr <: _NLS_N.Record; _NLSAddr(::_NLS_N.Never) = new(); end
_NLS_N.byte_size(::Type{_NLSAddr}) = 128
struct _NLSOther; a::Cint; b::Cint; end
struct _NLSOwn; n::Cint; at::_NLSAddr; end            # a caller's struct holding one
struct _NLSAligned; a::Cdouble; b::Cdouble; end
RepliBuild.AlignedRecords.@over_aligned _NLSAligned 16
struct _NLSAligned64; a::NTuple{8, Cdouble}; end
RepliBuild.AlignedRecords.@over_aligned _NLSAligned64 64

# What `ccall` makes of `x` at a position `P`.
_nls_plain(::Type{P}, x) where {P} = (c = Base.cconvert(P, x); GC.@preserve c Base.unsafe_convert(P, c); :passed)
_nls_thunk(::Type{P}, x) where {P} = (_NLS_J.pointer_arg(P, x); :passed)
_nls_try(f, P, x) = try f(P, x) catch e
    e isa ArgumentError && occursin("`_NLSAddr` is 128 bytes in C", e.msg) ? :refused : e isa MethodError ?
        (occursin("ambiguous", sprint(showerror, e)) ? :ambiguous : :no_method) : e
end

function _nls_arrays()
    T = _NLSAddr
    v() = Vector{T}(undef, 2)
    one = v()[1]
    return Pair{String,Any}["Vector" => v(), "Matrix" => Matrix{T}(undef, 1, 1), "similar" => similar(v()), "fill" => fill(one, 1),
        "literal" => [one], "Memory" => Memory{T}(undef, 1), "view" => view(v(), 1:1), "reshape" => reshape(v(), 1, 2),
        "reshaped view" => reshape(view(v(), 1:2), 1, 2), "Vector of (T, T)" => Vector{Tuple{T, T}}(undef, 1),
        "Vector of (Cint, T)" => Vector{Tuple{Cint, T}}(undef, 1), "Memory of (T,)" => Memory{Tuple{T}}(undef, 1)]
end
function _nls_refs()
    T = _NLSAddr
    v = Vector{T}(undef, 1)
    return Pair{String,Any}["RefValue" => Base.RefValue{T}(), "Ref(v, 1)" => Ref(v, 1), "Ref of (T,)" => Ref{Tuple{T}}(),
        "Ref of 3 T" => Ref(ntuple(_ -> v[1], 3)), "Ref of (Cint, T)" => Ref{Tuple{Cint, T}}(),
        "memoryref" => memoryref(Memory{T}(undef, 1)), "memoryref of (T, T)" => memoryref(Memory{Tuple{T, T}}(undef, 1)),
        "Ref(tuples, 1)" => Ref(Vector{Tuple{T, T}}(undef, 1), 1)]
end

@testset "storage of a type with no layout is refused at every pointer" begin
    T = _NLSAddr
    pointers = (Ptr{T}, Ptr{_NLSOther}, Ptr{Cvoid}, Ptr{UInt8}, Ptr{Ptr{Cvoid}}, Ptr{_NLSAligned}, Ptr{_NLSAligned64})
    storages = vcat(_nls_arrays(), _nls_refs())
    @test length(storages) == 20
    @test [(n, P, r) for (n, x) in storages for P in pointers for r in (_nls_try(_nls_plain, P, x),) if r !== :refused] == []
    # `Ref{P}` positions: what is an address there is refused, the rest has no conversion.
    @test [(n, r) for (n, x) in vcat(_nls_arrays(), _nls_refs()) for r in (_nls_try(_nls_plain, Ref{T}, x),)
           if !(r === :refused || (r === :no_method && n == "Ref of (Cint, T)"))] == []
    @test [(n, P, r) for (n, x) in storages for P in (Ref{_NLSOther}, Ref{_NLSAligned}, Ref{Ptr{Cvoid}})
           for r in (_nls_try(_nls_plain, P, x),) if !(r in (:refused, :no_method))] == []
    # A tuple of them at a `T *` spelled `Ref{T}`, and the address asked for by hand.
    one = Vector{T}(undef, 1)[1]
    @test _nls_try(_nls_plain, Ref{T}, (one, one)) === :refused
    for x in (Vector{T}(undef, 1), Base.RefValue{T}(), Ref{Tuple{T}}()), P in (Ptr{T}, Ptr{Cvoid})
        @test_throws Exception Base.unsafe_convert(P, x)
    end
    @test_throws ArgumentError pointer(Vector{T}(undef, 1))
    @test_throws ArgumentError pointer(Vector{T}(undef, 2), 2)
end

@testset "...and at a thunk's" begin
    T = _NLSAddr
    # A struct of the caller's own is found too, at any depth.
    own = Pair{String,Any}["Ref of a struct" => Ref{_NLSOwn}(), "Vector of a struct" => Vector{_NLSOwn}(undef, 1),
        "Vector of a struct in a tuple" => Vector{Tuple{Cint, Tuple{_NLSOwn}}}(undef, 1),
        "Vector of a Union" => Vector{Union{Nothing, T}}(undef, 1), "Ref of 9" => Ref{Tuple{fill(Cint, 8)..., T}}()]
    storages = vcat(_nls_arrays(), _nls_refs(), own)
    positions = (Ptr{T}, Ptr{_NLSOther}, Ptr{Cvoid}, Ptr{_NLS_J.Opaque}, Ptr{_NLS_J.Declared{:x}}, Cstring, _NLS_J.CharBuffer,
                 _NLS_J.ByValue{NTuple{128, UInt8}}, Ptr{_NLSAligned64})
    @test [(n, P, r) for (n, x) in storages for P in positions for r in (_nls_try(_nls_thunk, P, x),) if r !== :refused] == []
    @test _nls_try(_nls_thunk, _NLS_J.ClassRef{_NLSOther}, Base.RefValue{_NLSOwn}()) === :refused
end

@testset "what a caller really has passes" begin
    T = _NLSAddr
    b = zeros(UInt8, 128)
    addr(P, x) = (c = Base.cconvert(P, x); GC.@preserve c UInt(Base.unsafe_convert(P, c)))
    GC.@preserve b begin
        p = UInt(pointer(b))
        for P in (Ptr{T}, Ptr{_NLSOther}, Ptr{Cvoid}), x in (b, view(b, 1:128), Ptr{T}(p), Ptr{Cvoid}(p), memoryref(b.ref.mem))
            @test addr(P, x) == p
        end
        @test _NLS_J.pointer_arg(Ptr{_NLSOther}, Ptr{T}(p)).ptr == Ptr{Cvoid}(p) && _NLS_J.pointer_arg(Ptr{Cvoid}, b).ptr == Ptr{Cvoid}(p)
    end
    for x in (Vector{Ptr{T}}(undef, 1), Ref(Ptr{T}(C_NULL)), [(1, 2)], Ref((Cint(1), 2.0)), [_NLSOther(1, 2)], Ref(_NLSOther(1, 2)),
              [nothing], Ref(nothing), [()], Ref(()), Ref((Ptr{T}(C_NULL), 1)))
        @test (typeof(x), _nls_plain(Ptr{Cvoid}, x)) == (typeof(x), :passed)
        @test (typeof(x), _nls_thunk(Ptr{Cvoid}, x)) == (typeof(x), :passed)
    end
    # `Union{}` is below every type, a `Record` included.
    for x in (Union{}[], Memory{Union{}}(undef, 0)), P in (Ptr{Cvoid}, Ptr{_NLSOther}, Ptr{_NLSAligned}, Ptr{Ptr{Cvoid}}, Ptr{Cstring})
        @test _nls_plain(P, x) === :passed
    end
    for x in (Union{}[], Ref(Union{}[], 1)), P in (Ptr{Cvoid}, Ptr{Union{}})
        @test Base.unsafe_convert(P, Base.cconvert(P, x)) isa P
    end
    @test Base.unsafe_convert(Ptr{Union{}}, Union{}[]) isa Ptr{Union{}} && Base.unsafe_convert(Ptr{Cvoid}, Base.RefValue{Union{}}()) isa Ptr{Cvoid}
    @test _nls_plain(Ref{Ptr{Cvoid}}, Union{}[]) === :passed && pointer(Union{}[]) isa Ptr && _nls_thunk(Ptr{Cvoid}, Union{}[]) === :passed
    # An array of them is still a Julia array.
    v = Vector{T}(undef, 3)
    @test length(vcat(copy(v), v[2:3], reverse(v))) == 8 && length(resize!(push!(append!(copy(v), v), v[1]), 2)) == 2 && copy(v) == v
    @test isempty(detect_ambiguities(_NLS_N, Base))
end

@testset "which types hold one" begin
    T = _NLSAddr
    for X in (T, Tuple{T}, _NLSOwn, Tuple{Int, _NLSOwn}, NTuple{3, T}, @NamedTuple{a::Int, b::T}, Union{Nothing, T})
        @test (X, _NLS_N.held(X)) == (X, T)
    end
    for X in (Ptr{T}, Tuple{Ptr{T}}, _NLSOther, Int, Any, String, Vector{T}, Union{}, Tuple{}, Union{Nothing, Int})
        @test (X, _NLS_N.held(X)) == (X, nothing)
    end
end

# Some C functions leave by longjmp, so a wrapper holds no GC frame for these.
_nls_wrapper(s, p, n) = ccall(:memchr, Ptr{Cvoid}, (Ptr{UInt8}, Ptr{_NLSAddr}, Csize_t), s, p, n)
_nls_slot(p) = _NLS_J.pointer_arg(Ptr{_NLSAddr}, p).ptr
@testset "no GC frame for a string, a pointer or an integer" begin
    ir(f, types) = sprint(io -> code_llvm(io, f, types; debuginfo = :none))
    for types in (Tuple{String, Ptr{_NLSAddr}, Int}, Tuple{Ptr{UInt8}, Ptr{Cvoid}, Csize_t})
        text = ir(_nls_wrapper, types)
        @test occursin("memchr", text) && !occursin("gcframe", text)
    end
    @test !occursin("gcframe", ir(_nls_slot, Tuple{Ptr{Cvoid}}))
    # The question is answered at compile time.
    @test occursin(r"\{\s*top:[^\n]*\s*ret void\s*\}", ir(() -> _NLS_N.check_storage(Tuple{Int, _NLSOther, Ptr{_NLSAddr}}), Tuple{}))
end
