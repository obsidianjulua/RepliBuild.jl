include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const RB = M.RepliBuild                 # what `using RepliBuild` gives a user

const OSS = "std::ostringstream"
const OS = "std::ostream"
const OStream = M.basic_ostream_char_std_char_traits_char

case(OSS, "make") do
    s = M.std_ostringstream()
    M.os_write(s, 5)
    works((String(take!(s)), String(take!(s))), ("v=5", ""), "`M.std_ostringstream()`: one that lasts, passed at a std::ostream& and read with `take!`")
end
case(OSS, "return by reference") do
    o = fn(:oss_new)()
    try
        opaque(M.oss_text(o), "", "a pointer, a $(describe(o)); its text is read through the library, as a Julia String")
    finally
        M.oss_delete(o)
    end
end
case(OSS, "pass by reference") do
    o = fn(:oss_new)()
    try
        works(M.oss_text(o), "", "const std::ostringstream&, the pointer")
    finally
        M.oss_delete(o)
    end
end

case(OSS, "pass by reference") do
    s = M.std_ostringstream()
    M.os_write(s, 5)
    takes("v=5", "the stream `M.std_ostringstream` made") do
        M.oss_text(s)
    end
end
case(OS, "pass by reference") do
    # A std::ostringstream where a std::ostream& is taken, as C++ allows.
    o = fn(:oss_new)()
    try
        M.os_write(o, 5)
        works(M.oss_text(o), "v=5", "a std::ostringstream* passed as it came")
    finally
        M.oss_delete(o)
    end
end
case(OS, "pass by reference") do
    # The same, with the pointer converted by hand to the base class.
    o = fn(:oss_new)()
    try
        M.os_write(Ptr{OStream}(o), 5)
        works(M.oss_text(o), "v=5", "the pointer converted by hand: Ptr{$(nameof(OStream))}(o)")
    finally
        M.oss_delete(o)
    end
end
case(OS, "return by reference") do
    p = M.os_cout()
    p isa Ptr && p != C_NULL ? "OPAQUE std::cout comes back as a $(describe(p))" : "WRONG got $(repr(p))"
end

const ISS = "std::istringstream"
const IS = "std::istream"
case(IS, "pass by reference") do
    works((M.is_read(IOBuffer("41 x")), M.is_read("42"), M.is_read(Vector{UInt8}("43"))), (41, 42, 43), "an IO, a String, bytes")
end
case(IS, "make") do
    s = M.std_istringstream("10 20")
    works((M.is_read(s), M.is_read(s)), (10, 20), "`M.std_istringstream(\"10 20\")`: one that lasts, read on from call to call")
end
case(OS, "takes a Julia IO") do
    io = IOBuffer()
    takes("v=5v=6", "an IOBuffer") do
        M.os_write(io, 5); M.os_write(io, 6)
        String(take!(io))
    end
end
case(OS, "takes a Julia IO") do
    path = tempname()
    takes("v=7", "an open file") do
        open(io -> M.os_write(io, 7), path, "w")
        read(path, String)
    end
end
case(OS, "return by reference") do
    io = IOBuffer()
    r = M.os_chain(M.os_chain(io, 1), 2)
    works((r === io, String(take!(io))), (true, "1;2;"), "a function that returns the stream it was given returns the caller's IO")
end
case(OS, "kept by the library, called later") do
    s = M.std_ostringstream()
    k = M.ManagedSKeeper(s)
    e = try M.ManagedSKeeper(IOBuffer()); nothing catch err; err end
    M.SKeeper_say(k, 1)
    GC.@preserve s works((String(take!(s)), e isa ArgumentError), ("say 1", true), "a constructor that keeps the stream takes `M.std_ostringstream()`, and refuses an IO")
end
case(ISS, "pass by reference") do
    takes("all of it", "the stream `M.std_istringstream` made") do
        fn(:iss_rest)(M.std_istringstream("all of it"))
    end
end
done()
