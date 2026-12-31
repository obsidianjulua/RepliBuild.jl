# Writes wide.h, wide.c and wide.cpp into `dir`: records with a member type each.
#   Many    an anonymous union of a struct of floats and N anonymous structs, each
#           with one member of a type of its own (GLM's vec4 with its swizzles)
#   Few     the same with FEW, which one function may still answer
#   Wide    a plain struct of N such members, Julia's own fields
#   Packed  the same behind a char and packed, so held as bytes
const FEW = 15
function write_wide_library(dir, N)
    open(joinpath(dir, "wide.h"), "w") do io
        println(io, "#pragma once\n#ifdef __cplusplus\nextern \"C\" {\n#endif")
        for k in 1:N; println(io, "typedef struct T$k { int tag; } T$k;"); end
        for (name, n) in (("Few", FEW), ("Many", N))
            println(io, "typedef struct $name {\n    union {\n        struct { float x, y, z, w; };")
            for k in 1:n; println(io, "        struct { T$k m$k; };"); end
            println(io, "    };\n} $name;\nvoid make_$name($name *v, float x, float y, float z, float w);\nfloat sum_$name(const $name *v);")
        end
        println(io, "typedef struct Wide {")
        for k in 1:N; println(io, "    T$k m$k;"); end
        println(io, "} Wide;\n#pragma pack(push, 1)\ntypedef struct Packed {\n    char lead;")
        for k in 1:N; println(io, "    T$k m$k;"); end
        println(io, "} Packed;\n#pragma pack(pop)")
        for name in ("Wide", "Packed")
            println(io, "void fill_$name($name *v);\nint tag_$name(const $name *v, int k);")
        end
        println(io, "#ifdef __cplusplus\n}\n#endif")
    end
    for ext in ("c", "cpp"), io in (IOBuffer(),)
        println(io, "#include \"wide.h\"\n#include <string.h>")
        for name in ("Few", "Many")
            println(io, "void make_$name($name *v, float x, float y, float z, float w) { v->x = x; v->y = y; v->z = z; v->w = w; }")
            println(io, "float sum_$name(const $name *v) { return v->x + 10 * v->y + 100 * v->z + 1000 * v->w; }")
        end
        for name in ("Wide", "Packed")
            println(io, "void fill_$name($name *v) {")
            name == "Packed" && println(io, "    v->lead = 7;")
            for k in 1:N; println(io, "    v->m$k.tag = $(1000 + k);"); end
            println(io, "}\nint tag_$name(const $name *v, int k) {\n    switch (k) {")
            for k in 1:N; println(io, "    case $k: return v->m$k.tag;"); end
            println(io, "    }\n    return -1;\n}")
        end
        write(joinpath(dir, "wide.$ext"), take!(io))
    end
end
