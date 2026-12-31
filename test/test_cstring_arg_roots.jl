# =============================================================================
# A string at a `const char*` leaves the wrapper holding no GC root (2026-11-21)
#
# Found by the Hub's lua on the 4.6.0 release sweep: its deep test segfaulted
# in the collector, every run.
#
# Some C functions never return to their caller. `luaL_error`, `png_error`
# and libjpeg's `error_exit` leave by `longjmp`, and a Julia callback calls
# them to raise the library's error. The Julia frames between the jump and
# its landing are abandoned with their GC frames still linked, so the task's
# GC stack points into dead stack memory until the function that made the
# protected call returns, and a collection in that window reads it.
#
# A wrapper on that path must therefore have no GC frame. Before #130 it had
# none: `ccall(…, (Ptr{UInt8},), s)` on a `String` roots nothing. #130 bound a
# `const char*` argument through `JITManager.cstring_arg`, which called Base's
# `Cstring` conversion: inlined, its `throw` builds a message, and that gave
# the whole wrapper a frame.
#
# `cstring_arg(::String)` now inlines to one `memchr` and the argument itself,
# with the refusal out of line. This file reads the compiled wrapper, so it
# needs no toolchain; test_longjmp_wrappers_live.jl makes the jump.
# =============================================================================

using Test
using RepliBuild
using InteractiveUtils: code_llvm

const _CAR_JM = RepliBuild.JITManager
const _CAR_W = RepliBuild.Wrapper

# The conversion both generators and the varargs path emit, taken from the
# generator, inside the two call shapes they emit around it. The library is
# never opened: only compiled code is read.
const _CAR_CONV = _CAR_W._cstring_param_arg("message", "const char*", "Ptr{UInt8}")
const _CAR_MOD = Module(:CstringArgRoots)
Core.eval(_CAR_MOD, :(import RepliBuild))
Core.eval(_CAR_MOD, Meta.parse("""
function plain(message::Any)::Cvoid
    message_c = $(_CAR_CONV)
    return ccall((:lj_fail, "libnowhere"), Cvoid, (Ptr{UInt8},), message_c)
end"""))
Core.eval(_CAR_MOD, Meta.parse("""
function variadic(message::Any, va_1::Integer)::Cint
    message_c = $(_CAR_CONV)
    return @ccall "libnowhere".lj_failf(message_c::Ptr{UInt8}; va_1::Cint)::Cint
end"""))
# A `char*` that is not `const` (2026-11-23): a buffer, where a string is
# refused. The wrapper keeps an integer beside it, as `cs_copy`'s `cap`.
const _CAR_BUF = _CAR_W._cstring_param_arg("dst", "char*", "Ptr{UInt8}")
Core.eval(_CAR_MOD, Meta.parse("""
function writes(dst::Any, cap::Integer)::Cvoid
    dst_c = $(_CAR_BUF)
    cap_c = Csize_t(cap)
    return ccall((:lj_fill, "libnowhere"), Cvoid, (Ptr{UInt8}, Csize_t), dst_c, cap_c)
end"""))
# The same call shape with the `const char*` conversion: what a `Vector`
# costs there already, the baseline the buffer may not exceed.
Core.eval(_CAR_MOD, Meta.parse("""
function writes_before(dst::Any, cap::Integer)::Cvoid
    dst_c = $(_CAR_CONV)
    cap_c = Csize_t(cap)
    return ccall((:lj_fill, "libnowhere"), Cvoid, (Ptr{UInt8}, Csize_t), dst_c, cap_c)
end"""))
# A `void*` (2026-12-31), which binds what takes a returned `Cstring` too.
const _CAR_VOID = _CAR_W._cstring_param_arg("p", "void*", "Ptr{Cvoid}")
Core.eval(_CAR_MOD, Meta.parse("""
function untyped(p::Any)::Cvoid
    p_c = $(_CAR_VOID)
    return ccall((:lj_give, "libnowhere"), Cvoid, (Ptr{Cvoid},), p_c)
end"""))
# What a wrapper was before the conversion existed.
Core.eval(_CAR_MOD, :(bare(message::Any)::Cvoid =
    ccall((:lj_fail, "libnowhere"), Cvoid, (Ptr{UInt8},), message)))

# A function that returns `char*` (2026-12-24): the argument is kept until the
# characters are copied, since they may be its own. The whole text is the
# generator's: `_text_arguments` and `_cstring_wrapper_pair` as both plain
# paths call them, and the varargs path's own functions.
Core.eval(_CAR_MOD, :(const LIBRARY_PATH = "libnowhere"))
function _car_text(name, params, free)
    sig = join(("$(n)::$(t in ("Cint", "Csize_t") ? "Integer" : "Any")" for (n, t, _) in params), ", ")
    setup = ""
    locals = String[]
    for (n, t, c) in params
        conv = t in ("Cint", "Csize_t") ? "$t($n)" : _CAR_W._cstring_param_arg(n, c, t)
        conv === nothing || (setup *= "    $(n)_c = $conv\n")
        push!(locals, conv === nothing ? n : "$(n)_c")
    end
    types = [t for (_, t, _) in params]
    call = "ccall((:$name, LIBRARY_PATH), Cstring, ($(join(types, ", ")),), $(join(locals, ", ")))"
    return _CAR_W._cstring_wrapper_pair(name, sig, "$setup    ptr = $call", "$setup    return $call", free;
        head = "$setup    ", within = _CAR_W._within_call(call, _CAR_W._text_arguments(locals, types), String[]))
end
const _CAR_TEXTS = Dict(
    "after" => _car_text("after", [("s", "Ptr{UInt8}", "const char*"), ("c", "Cint", "int")], ""),
    "second" => _car_text("second", [("a", "Ptr{UInt8}", "const char*"), ("b", "Ptr{UInt8}", "const char*")], ""),
    "put" => _car_text("put", [("dst", "Ptr{UInt8}", "char*"), ("src", "Ptr{UInt8}", "const char*")], ""),
    "named" => _car_text("named", [("ptr", "Ptr{UInt8}", "const zchar*"), ("h", "Ptr{Cvoid}", "void*")], ""),
    "count" => _car_text("count", [("h", "Ptr{Cvoid}", "void*"), ("i", "Cint", "int")], ""))
const _CAR_VARARGS = first(_CAR_W.generate_vararg_wrappers("pickf", "pickf", "pickf",
    [Dict{String,Any}("name" => "fmt", "julia_type" => "Ptr{UInt8}", "c_type" => "const char*"),
     Dict{String,Any}("name" => "varargs...", "julia_type" => "")],
    Dict{String,Any}("julia_type" => "Cstring", "c_type" => "const char*"),
    [["Cint"], ["Cstring"]], false, "pickf(const char*, ...)", :c))
for text in [collect(values(_CAR_TEXTS)); _CAR_VARARGS]
    Core.eval(_CAR_MOD, Meta.parseall(text))
end

_car_ir(f, T) = sprint(io -> code_llvm(io, f, T; debuginfo = :none))
# Julia's GC lowering names the frame it allocates.
_car_frame(f, T) = occursin("gcframe", _car_ir(f, T))

@testset "A string argument on a ccall path holds no GC root" begin

    @testset "the generator emits the conversion this file compiles" begin
        @test _CAR_CONV == "RepliBuild.JITManager.cstring_arg(message)"
    end

    @testset "a String is passed as itself" begin
        s = "left by longjmp"
        @test _CAR_JM.cstring_arg(s) === s
        @test _CAR_JM.cstring_arg("") === ""
        # A string of another type is still copied, which terminates it.
        sub = SubString("hello world", 1, 5)
        c = _CAR_JM.cstring_arg(sub)
        @test c isa String && c == "hello"
        # What is not a string passes as it came.
        v = UInt8[0x61, 0x00]
        @test _CAR_JM.cstring_arg(v) === v
        @test _CAR_JM.cstring_arg(C_NULL) === C_NULL
        cu = codeunits("a\0b")
        @test _CAR_JM.cstring_arg(cu) === cu
    end

    @testset "an embedded NUL is refused, and the message says what to pass" begin
        for bad in ("ab\0cd", SubString("xab\0cd", 2), "\0")
            err = try
                _CAR_JM.cstring_arg(bad)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = err isa ArgumentError ? err.msg : ""
            @test occursin("embedded NULs are not allowed in C strings", msg)
            @test occursin("codeunits", msg)
        end
        @test _CAR_JM.cstring_arg("no nul") == "no nul"
    end

    @testset "the wrapper compiled for a String has no GC frame" begin
        # The detector sees a frame where there has to be one: a SubString's
        # copy is rooted across the call. Without this the checks below would
        # pass on a Julia that names the frame differently.
        @test _car_frame(_CAR_MOD.plain, (SubString{String},))

        @test !_car_frame(_CAR_MOD.bare, (String,))
        @test !_car_frame(_CAR_MOD.plain, (String,))
        @test !_car_frame(_CAR_MOD.variadic, (String, Int))
        # Pointers and C strings never had one.
        @test !_car_frame(_CAR_MOD.plain, (Ptr{UInt8},))
        @test !_car_frame(_CAR_MOD.plain, (Cstring,))
    end

    @testset "a char* that is not const gives a pointer, a buffer or an integer nothing new to hold" begin
        @test _CAR_BUF == "RepliBuild.JITManager.char_buffer_arg(dst)"
        @test !_car_frame(_CAR_MOD.writes, (Ptr{UInt8}, Int))
        @test !_car_frame(_CAR_MOD.writes, (Ptr{Cvoid}, Int32))
        # A `Vector`'s memory is rooted across any `ccall` by Base; the buffer
        # conversion adds nothing to that.
        @test _car_frame(_CAR_MOD.writes, (Vector{UInt8}, Int)) == _car_frame(_CAR_MOD.writes_before, (Vector{UInt8}, Int))
        # A string never reaches the call: the refusal is a call, out of line,
        # and nothing after it runs.
        ir = _car_ir(_CAR_MOD.writes, (String, Int))
        @test occursin("char_buffer_arg", ir) || occursin("_refuse_string_at_char_buffer", ir)
        @test occursin("unreachable", ir) && !occursin("lj_fill", ir)
        @test !_car_frame(_CAR_MOD.writes, (String, Int))
        @test !occursin("gc_pool_alloc", ir) && !occursin("gc_small_alloc", ir) && !occursin("jl_alloc", ir)
    end

    @testset "a void* gives none of what C passes there anything to hold" begin
        @test _CAR_VOID == "RepliBuild.JITManager.void_pointer_arg(p)"
        for T in (Ptr{Cvoid}, Ptr{UInt8}, Cstring)
            @test (T, _car_frame(_CAR_MOD.untyped, (T,))) == (T, false)
        end
    end

    @testset "the refusal is a call, not inlined code" begin
        ir = _car_ir(_CAR_MOD.plain, (String,))
        @test occursin("_refuse_embedded_nul", ir)
        @test occursin("memchr", ir)
        # The message is built in the callee: nothing here allocates.
        @test !occursin("gc_pool_alloc", ir) && !occursin("gc_small_alloc", ir) &&
              !occursin("jl_alloc", ir)
    end

    @testset "a char* return: the argument is kept until its characters are copied" begin
        @test _CAR_W._text_arguments(["s_c", "n_c", "b", "h", "t"],
                                     ["Ptr{UInt8}", "Cint", "Ptr{Cchar}", "Ptr{Cvoid}", "Cstring"]) == ["s_c", "b", "t"]
        @test occursin("return (GC.@preserve s_c begin", _CAR_TEXTS["after"])
        @test occursin("return (GC.@preserve a_c b_c begin", _CAR_TEXTS["second"])
        @test occursin("return (GC.@preserve dst_c src_c begin", _CAR_TEXTS["put"])
        # An argument named as the result's own local: kept before the call
        # rebinds the name, so it is the argument that is kept.
        @test occursin("return (GC.@preserve ptr begin\n        ptr = ccall(", _CAR_TEXTS["named"])
        # No text among the arguments: the text it always had.
        @test !occursin("@preserve", _CAR_TEXTS["count"])
        @test occursin("    ptr == C_NULL && return nothing\n    s = unsafe_string(ptr)\n    return s\nend", _CAR_TEXTS["count"])
        # The tail of a variadic call too, its string converted to a named copy.
        @test occursin("return (GC.@preserve fmt_c begin", _CAR_VARARGS)
        @test occursin("    va_1_c = Base.cconvert(Cstring, va_1)\n    return (GC.@preserve fmt_c va_1_c begin", _CAR_VARARGS)
        @test occursin("; va_1_c::Cstring)::Cstring", _CAR_VARARGS)
        # `<name>_ptr` hands the address back and keeps nothing.
        @test all(t -> !occursin("@preserve", split(t, "_ptr(")[end]), values(_CAR_TEXTS))
    end

    @testset "and that is no GC frame for a String, a pointer or an integer" begin
        # The detector sees one where there has to be one.
        @test _car_frame(_CAR_MOD.after, (SubString{String}, Int))
        S, P = String, Ptr{UInt8}
        cases = [(_CAR_MOD.after, (S, Int)), (_CAR_MOD.after, (P, Int32)), (_CAR_MOD.after, (Ptr{Cvoid}, Int)),
                 (_CAR_MOD.after, (Cstring, Int)), (_CAR_MOD.second, (S, S)), (_CAR_MOD.second, (S, P)),
                 (_CAR_MOD.put, (P, S)), (_CAR_MOD.named, (S, Ptr{Cvoid})), (_CAR_MOD.count, (Ptr{Cvoid}, Int)),
                 (_CAR_MOD.pickf, (S,)), (_CAR_MOD.pickf_Cint, (S, Int)), (_CAR_MOD.pickf_Cstring, (S, Cstring))]
        checked = 0
        for (f, T) in cases
            ir = _car_ir(f, T)
            @test (nameof(f), T, occursin("gcframe", ir)) == (nameof(f), T, false)
            @test occursin("cstr_to_string", ir)     # the copy is in this function
            checked += 1
        end
        @test checked == length(cases) == 12
        # Inlined into a callback whose string is its own argument or a literal.
        Core.eval(_CAR_MOD, :(raises(x) = (after(x, 1); Int32(0))))
        Core.eval(_CAR_MOD, :(raises_literal() = (after("left by longjmp", 1); Int32(0))))
        @test !_car_frame(_CAR_MOD.raises, (String,))
        @test !_car_frame(_CAR_MOD.raises_literal, ())
    end
end
