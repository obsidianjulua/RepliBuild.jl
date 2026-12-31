# A C project's headers are read as C (`ClangJLBridge._extract_enums_via_ast!`).
# Every header was parsed as C++, so one that spells `_Bool` (libvterm's) did not
# parse, and the enums and constants only it has were missing from the wrapper
# with no message. The language is the project's (`[wrap] language`), and a header
# that cannot be read is named in a `wrap:` line with its first error. No library
# is built: libclang reads the headers in a child. The live twin is
# test_c_header_walk_live.jl.

using Test
using RepliBuild

const CHW_CJB = RepliBuild.ClangJLBridge

# The walk of one header of this text, and the `wrap:` lines it said.
function chw_walk(text; name = "h.h", kw...)
    dir = mktempdir()
    h = joinpath(dir, name)
    write(h, text)
    local r
    logs = Test.collect_test_logs(() -> (r = CHW_CJB.extract_header_types([h], String[]; kw...)))[1]
    return (r["enums"], r["anon_enum_constants"], [String(l.message) for l in logs if startswith(string(l.message), "wrap:")])
end

const CHW_C_ONLY = """
struct S { _Bool on : 1; int class; };
int f(const char *restrict s);
enum { OFF, CURLY = 9 };
enum { BIG = 0x80000000u };
enum Named { LOW = -5, HIGH = 7 };
typedef enum { T1 = 1 } Tdef;
"""

@testset "a C project's header is parsed as C" begin
    # `.hpp` as well: the language is the project's, never the file name's.
    for name in ("h.h", "h.hpp")
        (enums, anon, said) = chw_walk(CHW_C_ONLY; name, language = :c)
        @test anon[1:2] == [("OFF", "Cint", 0), ("CURLY", "Cint", 9)]
        @test only(filter(c -> c[1] == "BIG", anon))[3] == 2147483648
        @test sort(get(enums, "Named", Tuple{String,Int}[])) == [("HIGH", 7), ("LOW", -5)]
        @test get(enums, "Tdef", Tuple{String,Int}[]) == [("T1", 1)]     # a typedef names it in C too
        @test !("T1" in first.(anon))
        @test isempty(said)
    end
end

@testset "a header C cannot read by itself is still read as C++" begin
    # `bool` with `<stdbool.h>` left to the includer: read until now, and still.
    (enums, anon, said) = chw_walk("struct S { bool on; };\nenum { KEPT = 4 };\nenum E { E1 = 2 };\n"; language = :c)
    @test anon == [("KEPT", "Cint", 4)]
    @test enums == Dict("E" => [("E1", 2)])
    @test isempty(said)
end

@testset "a header nothing was read from is said, with its first error" begin
    (enums, anon, said) = chw_walk("#error \"define CONFIG first\"\nenum { LOST = 1 };\n"; name = "needs.h", language = :c)
    @test isempty(enums) && isempty(anon)
    @test length(said) == 1
    @test occursin("needs.h", said[1]) && occursin("define CONFIG first", said[1])

    # A C++ project is not read as C, and says so of a header that is C alone.
    (_, anon, said) = chw_walk(CHW_C_ONLY; language = :cpp)
    @test isempty(anon)
    @test length(said) == 1 && occursin("_Bool", said[1])
end

@testset "a header another one brought in is missing nothing" begin
    # miniz's `miniz_zip.h` needs what `miniz.h` declares before including it.
    mktempdir() do dir
        write(joinpath(dir, "main.h"), "typedef int need;\n#include \"part.h\"\n")
        write(joinpath(dir, "part.h"), "enum { PART = 6 };\nneed f(void);\n")
        hs = [joinpath(dir, "part.h"), joinpath(dir, "main.h")]
        local r
        logs = Test.collect_test_logs(() -> (r = CHW_CJB.extract_header_types(hs, String[]; language = :c)))[1]
        @test r["anon_enum_constants"] == [("PART", "Cint", 6)]
        @test isempty(logs)
        # Alone it is.
        logs = Test.collect_test_logs(() -> CHW_CJB.extract_header_types(hs[1:1], String[]; language = :c))[1]
        @test length(logs) == 1 && occursin("part.h", String(logs[1].message))
    end
end

@testset "many headers: one entry per error" begin
    unread = vcat([("/a/same$i.h", "setup.h:1: error") for i in 1:10], [("/a/h$i.h", "error $i.") for i in 1:6])
    logs = Test.collect_test_logs(() -> CHW_CJB._report_unread_headers(unread))[1]
    text = String(only(logs).message)
    @test occursin("wrap: 16 header(s)", text)
    @test occursin("same8.h and 2 more: setup.h:1: error", text) && count("setup.h:1", text) == 1
    @test occursin("h4.h: error 4.", text) && !occursin("error 5.", text)
    @test occursin("and 2 more, stopped by other errors", text)
    @test isempty(Test.collect_test_logs(() -> CHW_CJB._report_unread_headers(Tuple{String,String}[]))[1])
end
