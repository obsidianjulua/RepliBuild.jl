# `Any` is refused as a `[wrap.varargs]` type (2026-12-06).
#
# A `@ccall` slot typed `Any` passes the Julia object itself, its
# `jl_value_t*`, so the C function reads the address of the box and never the
# value the caller passed. The Hub's lua recipe listed `["Any"]` for
# `lua_pushfstring` (for `%p`), and `lua_pushfstring_Any(L, "%p",
# Ptr{Cvoid}(0x1234))` printed a heap address with no error. The engine listed
# `Any` as allowed and `_assert_no_any_ccall_argument` exempted the variadic
# tail, so nothing refused it. `"Ptr{Cvoid}"` is the type that does the job.
#
# Toolchain-free: the calls go to the C runtime's own `sprintf`.

using Test
using Libdl
using RepliBuild

const VA_W = RepliBuild.Wrapper

# `int sprintf(char *buf, const char *fmt, ...)`, as the metadata spells it.
const VA_PARAMS = [
    Dict{String,Any}("name" => "buf", "julia_type" => "Ptr{UInt8}", "c_type" => "char*"),
    Dict{String,Any}("name" => "fmt", "julia_type" => "Ptr{UInt8}", "c_type" => "const char*"),
    Dict{String,Any}("name" => "varargs...", "julia_type" => "", "c_type" => "..."),
]
const VA_RET = Dict{String,Any}("julia_type" => "Cint", "c_type" => "int")
const VA_DEMANGLED = "sprintf(char*, const char*, ...)"

va_generate(overloads) = VA_W.generate_vararg_wrappers(
    "sprintf", "sprintf", "sprintf", VA_PARAMS, VA_RET, overloads, false, VA_DEMANGLED, :c)

@testset "variadic Any is refused" begin
    err = try
        VA_W._validate_vararg_type("lua_pushfstring", "Any"); nothing
    catch e; e end
    @test err isa ErrorException
    # It names the entry, says why, and names the type to use.
    @test occursin("[wrap.varargs.lua_pushfstring]", err.msg)
    @test occursin("jl_value_t*", err.msg)
    @test occursin("lua_pushfstring = [[\"Ptr{Cvoid}\"]]", err.msg)

    # The refusal reaches the emission path both generators call, in any
    # position of an overload.
    @test_throws ErrorException va_generate([["Any"]])
    @test_throws ErrorException va_generate([["Cint"], ["Cint", "Any"]])

    # A typo's error lists the allowed types, and `Any` is not among them.
    typo = try
        VA_W._validate_vararg_type("f", "Cnit"); nothing
    catch e; e end
    @test typo isa ErrorException
    allowed = match(r"Allowed: (.*), or Ptr", typo.msg)
    @test allowed !== nothing
    @test !("Any" in split(allowed.captures[1], ", "))
    @test "Cint" in split(allowed.captures[1], ", ")
    @test !("Any" in VA_W._VARARG_ALLOWED_TYPES)

    # A pointer is still accepted, and its signature still takes anything.
    @test VA_W._validate_vararg_type("f", "Ptr{Cvoid}") === nothing
    @test VA_W._vararg_sig_type("Ptr{Cvoid}") == "Any"
end

@testset "a variadic Any in emitted text is refused at write" begin
    # The guard used to exempt the variadic tail; nothing is exempt now.
    offenders(src) = VA_W._any_foreign_call_arguments(src)
    @test offenders("""
    function lua_pushfstring_Any(L::Any, fmt::Any, va_1::Any)
        ptr = @ccall LIBRARY_PATH.var"lua_pushfstring"(L::Ptr{lua_State}, fmt::Ptr{UInt8}; va_1::Any)::Cstring
    end
    """) == [("lua_pushfstring_Any", "@ccall")]
    @test offenders("""
    function f_two(fmt::Any, va_1::Any, va_2::Any)
        @ccall LIBRARY_PATH.var"f"(fmt::Ptr{UInt8}; va_1::Cint, va_2::Any)::Cint
    end
    """) == [("f_two", "@ccall")]
    @test isempty(offenders("""
    function f_ptr(fmt::Any, va_1::Any)
        @ccall LIBRARY_PATH.var"f"(fmt::Ptr{UInt8}; va_1::Ptr{Cvoid})::Cint
    end
    """))
    @test_throws ErrorException VA_W._assert_no_any_ccall_argument("""
    function lua_pushfstring_Any(L::Any, fmt::Any, va_1::Any)
        @ccall LIBRARY_PATH.var"lua_pushfstring"(L::Ptr{Cvoid}, fmt::Ptr{UInt8}; va_1::Any)::Cstring
    end
    """, "Lua")
end

@testset "Ptr{Cvoid} carries the address the caller passed" begin
    # A Linux handle resolves a name through the library's dependencies, so
    # libjulia's path reaches libc; Windows looks only in the named DLL.
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    @test Libdl.dlsym(Libdl.dlopen(libref), :sprintf; throw_error = false) !== nothing

    code, exports = va_generate([["Ptr{Cvoid}"]])
    @test exports == ["sprintf", "sprintf_PtrCvoid"]
    @test occursin("; va_1::Ptr{Cvoid})::Cint", code)

    # `%p` prints `0x1234` on glibc and `0000000000001234` on msvcrt.
    read_p(buf, n) = parse(UInt, replace(String(buf[1:n]), r"^0x" => ""); base = 16)
    function call_p(mod, x)
        buf = zeros(UInt8, 64)
        n = Base.invokelatest(getfield(mod, :sprintf_PtrCvoid), buf, "%p", x)
        return read_p(buf, n)
    end

    holder = Module(:VaAnyHolder)
    Core.eval(holder, :(const LIBRARY_PATH = $libref))
    Core.eval(holder, :(import RepliBuild))
    Base.include_string(holder, code)
    @test call_p(holder, Ptr{Cvoid}(UInt(0x1234))) == 0x1234
    v = UInt8[1, 2, 3]
    @test call_p(holder, v) == UInt(pointer(v))     # an array passes its data's address

    # What the refusal keeps out: the same overload with its slot typed `Any`
    # prints the address of the box, not the pointer it holds.
    old = replace(code, "va_1::Ptr{Cvoid})::Cint" => "va_1::Any)::Cint")
    @test old != code
    boxed = Module(:VaAnyBoxed)
    Core.eval(boxed, :(const LIBRARY_PATH = $libref))
    Core.eval(boxed, :(import RepliBuild))
    Base.include_string(boxed, old)
    @test call_p(boxed, Ptr{Cvoid}(UInt(0x1234))) != 0x1234
end
