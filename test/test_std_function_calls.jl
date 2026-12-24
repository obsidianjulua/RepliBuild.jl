# =============================================================================
# A std::function Julia holds, and calls (2026-12-02)
#
# A `std::function` the library returns by value was refused: it has no layout
# here and C++ returns it through a hidden pointer the thunk did not pass. It
# is now built in the caller's buffer, like a standard container, and held
# there (`CxxObjects.Owned`), ended by the destructor the build compiled. That
# object, and one the library owns behind a pointer, are called from Julia
# through the function the build compiled per type
# (`replibuild_own_fncall_<n>`), which catches what the call throws: an empty
# one is an exception, never the end of the process.
#
# What this file holds, with no compiler:
#
#   * which returns are built in the caller's buffer, and that every other
#     record C++ returns through a hidden pointer keeps its refusal;
#   * the thunk for one: void, the buffer in slot 0, forwarded as the hidden
#     return pointer, on x86-64 and on AArch64;
#   * the call from Julia (`CxxFunctions.call`), with this file's own C
#     function standing in for the build's: arguments converted and stored as
#     the convention says, the result read back, an empty function, a C++
#     exception, a Julia error on its way back;
#   * call syntax on a held object and on a typed pointer, in the wrapper
#     text, and the refusal where the build did not describe the type.
#
# test_std_function_live.jl builds a library and calls it.
# =============================================================================

using Test
using RepliBuild

const _SC_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _SC_CF = RepliBuild.CxxFunctions
const _SC_CX = RepliBuild.CxxObjects
const _SC_J = RepliBuild.JITManager
const _SC_W = RepliBuild.Wrapper

const _SC_F = "function<int (int)>"
const _SC_T = NTuple{16, UInt8}

struct _SCBoom <: Exception
    n::Int
end

# This file's stand-in for `replibuild_own_fncall_<n>` of a C++
# `std::function<int(int, float&)>`: the "function object" at `target` is one
# word, the status this answers with. Called (0), it reads the int from the
# first slot and the ADDRESS in the second, as the unit does for a value and
# for a reference, writes through the reference, and returns their sum.
const _SC_SEEN = Any[]
function _sc_caller(target::Ptr{Cvoid}, ret::Ptr{Cvoid}, args::Ptr{Ptr{Cvoid}}, err::Ptr{UInt8}, len::Csize_t)::Cint
    status = unsafe_load(Ptr{Int}(target))
    if status == 0
        x = unsafe_load(Ptr{Cint}(unsafe_load(args, 1)))
        fp = unsafe_load(Ptr{Ptr{Cfloat}}(unsafe_load(args, 2)))
        push!(_SC_SEEN, (x, unsafe_load(fp)))
        unsafe_store!(fp, unsafe_load(fp) + 1)
        unsafe_store!(Ptr{Cint}(ret), x + Cint(100))
    elseif status == 1
        msg = unsafe_load(Ptr{Int}(target), 2) == 0 ? "vector::at" :
              "RepliBuild: Julia error #$(unsafe_load(Ptr{Int}(target), 2)), thrown by a Julia function C++ called"
        unsafe_copyto!(err, pointer(msg), min(ncodeunits(msg) + 1, Int(len)))
    end
    return Cint(status)
end
_sc_void_caller(target::Ptr{Cvoid}, ret::Ptr{Cvoid}, args::Ptr{Ptr{Cvoid}}, err::Ptr{UInt8}, len::Csize_t)::Cint =
    (push!(_SC_SEEN, ret); Cint(0))
# ...and of a C++ `std::function<std::string(const std::string&, int)>`: the
# first slot holds the characters and their count, which C++ builds its own
# string from; what it returns goes, characters and count, to the function the
# result's sink names, while C++ still holds it.
function _sc_text_caller(target::Ptr{Cvoid}, ret::Ptr{Cvoid}, args::Ptr{Ptr{Cvoid}}, err::Ptr{UInt8}, len::Csize_t)::Cint
    status = unsafe_load(Ptr{Int}(target))
    if status == 0
        v = unsafe_load(Ptr{_SC_CF.TextView}(unsafe_load(args, 1)))
        n = unsafe_load(Ptr{Cint}(unsafe_load(args, 2)))
        mine = unsafe_string(v.p, v.n)                    # C++'s own string
        push!(_SC_SEEN, (mine, n))
        out = mine ^ n
        k = unsafe_load(Ptr{_SC_CF.TextSink}(ret))
        unsafe_load(Ptr{Int}(target), 2) == 0 &&
            GC.@preserve out ccall(k.put, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t), k.to, pointer(out), sizeof(out))
    end
    return Cint(status)
end
_sc_end(p::Ptr{Cvoid})::Cvoid = nothing

# A signature whose functions are this file's, marked found for this process.
function _sc_signature(ret, args; caller = _sc_caller)
    k = _SC_CX.Kind("function<test>", 16, 8, true, true, true, "e", "c", "m")
    k.ender = @cfunction(_sc_end, Cvoid, (Ptr{Cvoid},))
    k.process = _SC_CX._PROCESS[]
    sig = _SC_CF.Signature(k, _SC_CF.CONVENTION, ret, args, "mk", "cl", true, () -> C_NULL, "unused")
    sig.caller = caller === _sc_caller ?
        @cfunction(_sc_caller, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{UInt8}, Csize_t)) :
        caller === :text ?
        @cfunction(_sc_text_caller, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{UInt8}, Csize_t)) :
        @cfunction(_sc_void_caller, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{UInt8}, Csize_t))
    sig.process = _SC_CX._PROCESS[]
    return sig
end

@testset "A std::function Julia holds, and calls" begin

    ra = Dict{String,Any}(
        _SC_F => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "scope" => "std"),
        "variant<int, std::string>" => Dict{String,Any}("byte_size" => "0x28", "pass" => "reference", "scope" => "std"),
        "any_thing<int>" => Dict{String,Any}("byte_size" => "0x28", "pass" => "reference", "scope" => "std"),
        "variant<bool, double>" => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "scope" => "std"),
        "variant<S>" => Dict{String,Any}("pass" => "reference", "scope" => "std"),
        "function<void ()>" => Dict{String,Any}("pass" => "reference", "scope" => "std"),
        "function<bool ()>" => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "conflict" => true))
    fn(mangled, ret, ps = []) = Dict{String,Any}(
        "name" => "f", "mangled" => mangled, "demangled" => "f", "class" => "", "is_method" => false,
        "is_vararg" => false, "is_noexcept" => false,
        "parameters" => Any[Dict{String,Any}("name" => "a$i", "c_type" => c, "julia_type" => "Any") for (i, c) in enumerate(ps)],
        "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => "Any"))

    @testset "which returns are built in the caller's buffer" begin
        bytes = _SC_FG.returned_std_function_bytes
        @test bytes(_SC_F, ra) == 32
        @test bytes("const $_SC_F", ra) == 32
        @test bytes("std::$_SC_F", ra) == 32                       # a spelling the demangler gave
        # A reference or a pointer is an address, not a return by value.
        @test bytes("const $_SC_F&", ra) == 0
        @test bytes("const $_SC_F*", ra) == 0
        # Any other record returned through a hidden pointer, a size the DWARF
        # did not give, a name several types share, a type nothing describes.
        @test bytes("any_thing<int>", ra) == 0
        @test bytes("function<void ()>", ra) == 0
        @test bytes("function<bool ()>", ra) == 0
        @test bytes("function<double ()>", ra) == 0
        @test bytes("int", ra) == 0 && bytes("void", ra) == 0
        # A variant is the one other such return (2026-12-23), on the same
        # terms: by value, through a hidden pointer, at a size the DWARF gave.
        @test bytes("variant<int, std::string>", ra) == 40
        @test bytes("const std::variant<int, std::string>", ra) == 40
        @test bytes("const variant<int, std::string>&", ra) == 0
        @test bytes("variant<int, std::string>*", ra) == 0
        @test bytes("variant<bool, double>", ra) == 0
        @test bytes("variant<S>", ra) == 0

        structs = Dict{String,Any}()
        @test _SC_FG.by_value_crossing(_SC_F, structs, ra; ret = true)[1] === :indirect
        @test _SC_FG.returns_in_caller_buffer(fn("_Z5adderi", _SC_F, ["int"]), structs, ra)
        @test !_SC_FG.returns_in_caller_buffer(fn("_Z5twicev", "const $_SC_F*"), structs, ra)
        @test _SC_FG.thunk_crossings(fn("_Z5adderi", _SC_F, ["int"]), structs, ra).trap === nothing
        # Every other such return keeps its refusal, word for word.
        @test _SC_FG.returns_in_caller_buffer(fn("_Z4pickv", "variant<int, std::string>"), structs, ra)
        @test _SC_FG.thunk_crossings(fn("_Z4pickv", "variant<int, std::string>"), structs, ra).trap === nothing
        for (ret, m) in (("any_thing<int>", "_Z4makev"), ("function<void ()>", "_Z4nonev"), ("variant<S>", "_Z4sizev"))
            c = _SC_FG.thunk_crossings(fn(m, ret), structs, ra)
            @test (ret, c.trap) == (ret, "returns `$ret` by value, which C++ returns through a hidden pointer the thunk does not pass")
            @test !_SC_FG.returns_in_caller_buffer(fn(m, ret), structs, ra)
        end
    end

    @testset "the thunk: void, the buffer in slot 0" begin
        structs = Dict{String,Any}()
        f = fn("_Z5adderi", _SC_F, ["int"])
        for abi in (:sysv, :aapcs64, :win64)
            ir = _SC_FG.generate_function_thunks(Any[f], structs; may_throw = true, record_abi = ra, abi = abi)
            # The callee takes the hidden pointer first and returns nothing;
            # the thunk is the in-place one and returns nothing either.
            @test (abi, occursin("func.func private @_Z5adderi(!llvm.ptr, i32) \n", ir)) == (abi, true)
            @test (abi, occursin("func.func @_Z5adderi_thunk_inplace(%args_ptr: !llvm.ptr)  attributes { llvm.emit_c_interface } {", ir)) == (abi, true)
            @test (abi, occursin("%sret_slot = llvm.load %sret_cell : !llvm.ptr -> !llvm.ptr", ir)) == (abi, true)
            @test (abi, occursin(r"jlcs\.try_call %sret_slot, %\w+ \{ callee = @_Z5adderi[,} ]", ir)) == (abi, true)
            @test (abi, occursin(": (!llvm.ptr, i32) -> ()\n  return\n}", ir)) == (abi, true)
            @test (abi, occursin("_Z5adderi_thunk(", ir)) == (abi, false)
            # AArch64's indirect result register is reached only by the
            # statement, at the size the DWARF gave.
            @test (abi, occursin("\"sret:32\"", ir)) == (abi, abi === :aapcs64)
        end
        # A variant's thunk is the same one.
        ir = _SC_FG.generate_function_thunks(Any[fn("_Z4pickv", "variant<int, std::string>")], structs;
                                             may_throw = true, record_abi = ra, abi = :sysv)
        @test occursin("func.func private @_Z4pickv(!llvm.ptr) \n", ir)
        @test occursin("func.func @_Z4pickv_thunk_inplace(%args_ptr: !llvm.ptr)", ir) && !occursin("_Z4pickv_thunk(", ir)
        # The other record: no thunk, and the line says why.
        refused = Dict{String,String}()
        ir = _SC_FG.generate_function_thunks(Any[fn("_Z4makev", "any_thing<int>")], structs;
                                             may_throw = true, record_abi = ra, refused = refused)
        @test occursin("// no thunk for _Z4makev: returns `any_thing<int>` by value", ir)
        @test haskey(refused, "_Z4makev")
    end

    @testset "called from Julia: arguments in, the result out" begin
        empty!(_SC_SEEN)
        sig = _sc_signature(Cint, (Cint, Ptr{Cfloat}))
        target = Ref((0, 0))                       # status 0: called
        tp = Base.unsafe_convert(Ptr{Cvoid}, target)
        v = Ref(2.5f0)
        # Each argument converted as `ccall` converts one: an `Int8` is widened
        # before it is stored, and a `Ref` is the address C++ reads.
        r = GC.@preserve target _SC_CF.call(sig, tp, target, Int8(-3), v)
        @test r === Cint(97)
        @test _SC_SEEN == Any[(Cint(-3), 2.5f0)]
        @test v[] == 3.5f0                         # written through the reference
        @test (GC.@preserve target _SC_CF.call(sig, tp, target, 7, v)) === Cint(107)
        # What does not convert is an error before any C++ runs.
        n = length(_SC_SEEN)
        @test_throws InexactError GC.@preserve target _SC_CF.call(sig, tp, target, 2.5, v)
        @test_throws MethodError GC.@preserve target _SC_CF.call(sig, tp, target, "text", v)
        @test_throws InexactError GC.@preserve target _SC_CF.call(sig, tp, target, typemax(Int), v)
        # The arity is the C++ function's.
        e = try GC.@preserve target _SC_CF.call(sig, tp, target, 1); nothing catch err; err end
        @test e isa ArgumentError && occursin("2 argument(s): (Int32, Ptr{Float32}); 1 were given", e.msg)
        @test_throws ArgumentError GC.@preserve target _SC_CF.call(sig, tp, target, 1, v, 3)
        @test_throws ArgumentError _SC_CF.call(sig, C_NULL, nothing, 1, v)
        @test length(_SC_SEEN) == n                # none of them reached the function

        # A `void` result is `nothing`, and no result buffer is passed.
        vsig = _sc_signature(Cvoid, (); caller = :void)
        empty!(_SC_SEEN)
        @test (GC.@preserve target _SC_CF.call(vsig, tp, target)) === nothing
        @test _SC_SEEN == Any[C_NULL]
    end

    @testset "text: a Julia string in, a String out" begin
        empty!(_SC_SEEN)
        sig = _sc_signature(_SC_CF.Text, (_SC_CF.Text, Cint); caller = :text)
        call(status, args...; lost = 0) = (t = Ref((status, lost));
                                           GC.@preserve t _SC_CF.call(sig, Base.unsafe_convert(Ptr{Cvoid}, t), t, args...))
        r = call(0, "ab", 3)
        @test r == "ababab" && r isa String
        @test _SC_SEEN == Any[("ab", Cint(3))]
        # Any Julia string goes in, with every byte it has.
        @test call(0, SubString("xhéy\0x", 2, 6), 2) == "héy\0héy\0"
        @test call(0, "", 4) == ""
        big = "q" ^ 100_000
        @test call(0, big, 2) == big * big
        # What is no string is refused before C++ runs, by name.
        n = length(_SC_SEEN)
        for bad in (12, nothing, :sym, UInt8[0x61], Ref("a"))
            e = try call(0, bad, 1); nothing catch err; err end
            @test e isa ArgumentError && occursin("this argument is text", e.msg) && occursin(string(typeof(bad)), e.msg)
        end
        e = try call(0, "a"); nothing catch err; err end
        @test e isa ArgumentError && occursin("2 argument(s): (String, Int32); 1 were given", e.msg)
        @test length(_SC_SEEN) == n
        # An empty function and a C++ exception are what they were, with no text.
        @test_throws _SC_J.CxxException call(2, "a", 1)
        @test_throws _SC_J.CxxException call(1, "a", 1)
        # C++ answered "called" and no text arrived: said, never an empty String.
        e = try call(0, "a", 1; lost = 1); nothing catch err; err end
        @test e isa ErrorException && occursin("returned text, and no copy of it could be made", e.msg)
        # The function C++ calls with the text is one plain C function, and
        # nothing leaves it but its answer.
        out = Ref{Any}(nothing)
        GC.@preserve out begin
            # A copy that cannot be made (here: no characters to read) answers 1.
            @test _SC_CF._take_text(pointer_from_objref(out), Ptr{UInt8}(C_NULL), Csize_t(3)) == 1
            @test out[] === nothing
            @test _SC_CF._take_text(pointer_from_objref(out), pointer("xyz"), Csize_t(2)) == 0
        end
        @test out[] == "xy"
    end

    @testset "an empty function, a C++ exception, a Julia error" begin
        sig = _sc_signature(Cint, (Cint, Ptr{Cfloat}))
        v = Ref(0.0f0)
        call(status, id = 0) = (t = Ref((status, id)); GC.@preserve t _SC_CF.call(sig, Base.unsafe_convert(Ptr{Cvoid}, t), t, 1, v))
        # Empty: C++ would throw std::bad_function_call. An exception here.
        e = try call(2); nothing catch err; err end
        @test e isa _SC_J.CxxException
        @test e.message == "bad_function_call: the C++ `function<test>` is empty"
        # A C++ exception: its message.
        @test_throws _SC_J.CxxException("vector::at") call(1)
        # A Julia function C++ holds, called from Julia, threw: its own error.
        id = _SC_J.keep_julia_error(_SCBoom(5))
        @test_throws _SCBoom(5) call(1, Int(id))
        # A function of another build: said, not guessed.
        e = try call(3); nothing catch err; err end
        @test e isa ErrorException && occursin("not from the same build", e.msg)
    end

    @testset "call syntax on what Julia holds" begin
        empty!(_SC_SEEN)
        sig = _sc_signature(Cint, (Cint, Ptr{Cfloat}))
        o = _SC_CX.slot(_SC_T, sig.kind, "unused")
        GC.@preserve o unsafe_store!(Ptr{Int}(pointer_from_objref(o)), 0)      # status 0
        _SC_CX.born!(o)
        v = Ref(1.0f0)
        @test o(5, v) === Cint(105)
        @test v[] == 2.0f0
        # Released, it is no object, and says so before any C++ runs.
        _SC_CX.release!(o)
        e = try o(5, v); nothing catch err; err end
        @test e isa ArgumentError && occursin("was released", e.msg)
        @test length(_SC_SEEN) == 1
        # Any other held object is not a function.
        plain = _SC_CX.Kind("vector<int>", 16, 8, true, true, true, "e", "c", "m")
        plain.ender = @cfunction(_sc_end, Cvoid, (Ptr{Cvoid},))
        plain.process = _SC_CX._PROCESS[]
        p = _SC_CX.born!(_SC_CX.slot(_SC_T, plain, "unused"))
        e = try p(1); nothing catch err; err end
        @test e isa ArgumentError && e.msg == "a C++ `vector<int>` is not a function: it cannot be called."
    end

    @testset "the wrapper text" begin
        wfn(name, mangled, ret, retj, ps) = Dict{String,Any}(
            "name" => name, "mangled" => mangled, "demangled" => name,
            "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => false,
            "has_object_pointer" => nothing,
            "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in ps],
            "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => retj))
        fns = Any[
            wfn("adder", "_Z5adderi", _SC_F, "Any", [("k", "int", "Cint")]),
            wfn("named", "_Z5namedv", _SC_F, _SC_F, []),            # the metadata's other spelling of the return
            wfn("twice", "_Z5twicev", "const $_SC_F*", "Ptr{Cvoid}", []),
            wfn("apply", "_Z5applyRKSt8functionIFiiEEi", "int", "Cint", [("f", "const $_SC_F&", "Ref{$_SC_F}"), ("x", "int", "Cint")]),
            wfn("make", "_Z4makev", "any_thing<int>", "Any", []),
            wfn("pick", "_Z4pickv", "variant<int, std::string>", "Any", [])]
        own = Dict{String,Any}(_SC_F => Dict{String,Any}(
            "size" => 32, "align" => 8, "ends" => true, "copy" => true, "move" => true, "bitwise" => false,
            "end_symbol" => "replibuild_own_end_0", "copy_symbol" => "replibuild_own_copy_0",
            "move_symbol" => "replibuild_own_move_0", "from" => "test",
            "function" => Dict{String,Any}("version" => 1, "throws" => true, "ret" => [516, 0], "args" => Any[[516, 0]],
                                           "make_symbol" => "replibuild_own_fnmake_0", "call_symbol" => "replibuild_own_fncall_0")))
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "fns"
        root = "$(escape_string(dir))"
        [link]
        enable_lto = false
        [wrap]
        language = "cpp"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
        gen(ownership; skipped = Any[]) = (res = Base.invokelatest(_SC_W.generate_introspective_module_cpp, cfg, lib,
                     merge(Dict{String,Any}("functions" => deepcopy(fns), "globals" => Dict{String,Any}(),
                                            "struct_definitions" => Dict{String,Any}(), "record_abi" => deepcopy(ra)),
                           ownership === nothing ? Dict{String,Any}() :
                           Dict{String,Any}("ownership" => Dict{String,Any}("types" => deepcopy(ownership), "skipped" => skipped))),
                     "Fns", _SC_W.create_type_registry(cfg), true);
                 res isa Tuple ? String(first(res)) : String(res))
        body(text, name) = only(String[m.match for m in eachmatch(Regex("\\nfunction $(name)\\(.*?\\n\\s*end\\n", "s"), text)])

        text = gen(own)
        # Returned by value: the storage C++ builds into, held, never copied out.
        for f in ("adder", "named")
            b = body(text, f)
            @test (f, occursin("_rb_ret = RepliBuild.CxxObjects.slot(NTuple{32, UInt8}, _RB_OWN_0, LIBRARY_PATH)", b)) == (f, true)
            @test (f, occursin("_thunk_inplace\", RepliBuild.JITManager.slot_address(_rb_ret)", b)) == (f, true)
            @test (f, occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", b)) == (f, true)
            @test (f, occursin("slot_value", b) || occursin("return_slot", b) || occursin("Base.error", b)) == (f, false)
        end
        @test occursin("adder(k::Integer) -> RepliBuild.CxxObjects.Owned{NTuple{32, UInt8}}", text)
        # One the library owns comes back as a typed pointer, which is callable.
        @test occursin("\"_mlir_ciface__Z5twicev_thunk\", Ptr{function_int_int})", body(text, "twice"))
        @test occursin("\n(f::Ptr{function_int_int})(args...) = RepliBuild.CxxFunctions.call(_RB_FN_0, Ptr{Cvoid}(f), nothing, args...)\n", text)
        # Any other record returned through a hidden pointer is refused, as it was.
        @test occursin("which C++ returns through a hidden pointer the thunk does not pass", body(text, "make"))
        # ...and a variant the build said nothing of, with that reason.
        @test occursin("Base.error(", body(text, "pick")) && occursin("It returns `variant<int, std::string>` by value", body(text, "pick"))
        ex = Meta.parseall(text)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex.args)

        # Where the build did not describe the type, nothing could hold or end
        # the object: refused with what would make it callable, never returned
        # as a copy of its bytes.
        old = body(gen(nothing), "adder")
        @test occursin("Base.error(", old) && occursin("It returns `$_SC_F` by value", old)
        @test occursin("Build it again (delete .replibuild_cache/project_hash) and wrap", old)
        @test !occursin("slot_value", old) && !occursin("_thunk", old)
        asked = body(gen(Dict{String,Any}(); skipped = Any[Dict{String,Any}("key" => _SC_F, "reason" => "does not compile: no member named 'function'")]), "adder")
        @test occursin("cannot here: does not compile: no member named 'function'.", asked)
        @test occursin("the build did not ask its compiler about the type", body(gen(Dict{String,Any}()), "adder"))
        # ...and a type with no `function` facts is still held: its three
        # functions end and copy it. It just cannot be called.
        bare = Dict{String,Any}(_SC_F => filter(p -> first(p) != "function", own[_SC_F]))
        held = gen(bare)
        @test occursin("RepliBuild.CxxObjects.slot(NTuple{32, UInt8}, _RB_OWN_0, LIBRARY_PATH)", body(held, "adder"))
        @test !occursin("CxxFunctions", held)
    end
end
