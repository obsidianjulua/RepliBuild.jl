# ContainerValues.jl — a container whose elements have no address.
#
# Included by CxxContainers.jl; it is `module CxxContainers`. `std::vector<bool>` keeps
# bits: going through it gives values, and there is nothing to point at. The build
# compiled other functions for such a type (`Builder/OwnershipValues.jl`,
# `VALUES_PREAMBLE`):
#
#     replibuild_own_valread_<n>(o, from, out, cap)  copies its elements to out
#     replibuild_own_valmake_<n>(d, cols, n, which)  builds one, as `ctrmake` does
#     replibuild_own_valassign_<n>(to, from)         assigns one, as `ctrassign` does
#
# So its `Shape` has one part, a `Value`, and only reading one is another call. It is
# built, assigned, passed and held as any other container.

"A part that is plain data of `size` bytes and has no address: the container gives its value."
struct Value
    size::Int
end

"Whether a container's elements are read as values, having no address."
gives_values(s::Shape) = length(s.parts) == 1 && s.parts[1] isa Value

_fits(::Type{J}, p::Value) where {J} = J !== Nothing && _fits(J, Plain(p.size))
_block(::Type{E}, p::Value, s::Shape, xs, n::Int) where {E} = _block(E, Plain(p.size), s, xs, n)

@noinline _values_failed(s::Shape, n) =
    error(n == -2 ? "a C++ `$(s.kind.name)` says it holds another number of elements than going through it gives." :
                    "asking a C++ `$(s.kind.name)` for its elements threw a C++ exception.")

# The `cap` elements from the `from`th on (from 0), copied to `out`; how many it holds.
function _copy_values(s::Shape, obj::Ptr{Cvoid}, from::Int, out::Ptr, cap::Int)
    n = ccall(s.finder, Clonglong, (Ptr{Cvoid}, Csize_t, Ptr{Cvoid}, Csize_t), obj, from, out, cap)
    n < 0 && _values_failed(s, n)
    return Int(n)
end
_count_values(s::Shape, obj::Ptr{Cvoid}) = _copy_values(s, obj, 0, C_NULL, 0)
function _values(::Type{E}, s::Shape, obj::Ptr{Cvoid}) where {E}
    v = Vector{E}(undef, _count_values(s, obj))
    isempty(v) && return v
    n = GC.@preserve v _copy_values(s, obj, 0, pointer(v), length(v))
    n == length(v) || _changed(s, length(v), n)
    return v
end
