"""
    BlockingCalls

How a generated wrapper calls a function its recipe names in `[wrap] blocking`:
one that waits, for another thread, a lock, I/O or a loop that calls the user's
callbacks. During a plain `ccall` Julia's collector cannot run, so another Julia
thread, or a callback on a thread of the library, that needs a collection waits
for the caller, which waits for it. These calls are made with Julia's
`@ccall gc_safe = true`, and nothing else about them differs.

`@gc_safe` goes around a plain `ccall`; `invoke` and `invoke_aot_ptr` are
`JITManager`'s, for a call through a thunk. Which functions are called so is
`Wrapper/Utils/BlockingCalls.jl`'s to say.
"""
module BlockingCalls

import ..JITManager: GLOBAL_JIT, _jit_not_initialized_error, _lookup_cached, _aot_fptr_null, _arg_marshal_plan,
                     _invoke_call, _invoke_void, _check_pending_exception

"""
    @gc_safe ccall((:f, LIB), R, (A, B), a, b)

The same call, during which Julia's collector may run: `@ccall gc_safe = true`
with the target, types and arguments of the `ccall`.

The arguments are held for the call as `ccall` holds them. Memory whose address
the caller took itself (`pointer(x)`) is not, and must be held with
`GC.@preserve`. The function must return to its caller: one that leaves by
`longjmp` leaves the thread marked as outside Julia.
"""
macro gc_safe(call)
    (call isa Expr && call.head === :call && length(call.args) >= 4 && call.args[1] === :ccall &&
     call.args[4] isa Expr && call.args[4].head === :tuple && length(call.args) == 4 + length(call.args[4].args)) ||
        throw(ArgumentError("@gc_safe goes around a `ccall(target, R, (types...,), args...)`"))
    (target, R, types, args) = (call.args[2], call.args[3], call.args[4].args, call.args[5:end])
    f = target isa Expr && target.head === :tuple && length(target.args) == 2 ?
        Expr(:., target.args[2], target.args[1]) : Expr(:$, target)
    typed = Any[Expr(:(::), a, t) for (a, t) in zip(args, types)]
    return esc(Expr(:macrocall, GlobalRef(Base, Symbol("@ccall")), __source__, :(gc_safe = true),
                    Expr(:(::), Expr(:call, f, typed...), R)))
end

# The body of a thunk call, as `JITManager`'s own: `find` leaves the thunk's
# address in `fptr`. `Val(true)` is what makes the call collection-safe
# whether or not C++ holds a Julia function.
function _body(find, argtypes, returns::Bool)
    (setup, ptrs, preserve_args) = _arg_marshal_plan(argtypes)
    return quote
        $find
        $(setup...)
        inner_ptrs = Ptr{Cvoid}[$(ptrs...)]
        result = GC.@preserve $(preserve_args...) inner_ptrs begin
            $(returns ? :(_invoke_call(fptr, T, inner_ptrs, Val(true))) : :(_invoke_void(fptr, inner_ptrs, Val(true))))
        end
        _check_pending_exception()
        return $(returns ? :result : :nothing)
    end
end
const _BY_NAME = :((@atomic GLOBAL_JIT.initialized) || _jit_not_initialized_error(); fptr = _lookup_cached(name))
const _BY_ADDRESS = :(fptr == C_NULL && _aot_fptr_null())

"`JITManager.invoke`, collection-safe."
@generated invoke(name::String, ::Type{T}, args::Vararg{Any, N}) where {T, N} = _body(_BY_NAME, args, true)
@generated invoke(name::String, args::Vararg{Any, N}) where {N} = _body(_BY_NAME, args, false)

"`JITManager.invoke_aot_ptr`, collection-safe."
@generated invoke_aot_ptr(fptr::Ptr{Cvoid}, ::Type{T}, args::Vararg{Any, N}) where {T, N} = _body(_BY_ADDRESS, args, true)
@generated invoke_aot_ptr(fptr::Ptr{Cvoid}, args::Vararg{Any, N}) where {N} = _body(_BY_ADDRESS, args, false)

end # module BlockingCalls
