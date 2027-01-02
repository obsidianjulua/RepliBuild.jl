"""
    LibraryOpen

The flags a wrapped library is opened with: by RepliBuild while a wrapper runs
(`flags`), by the wrapper, whose text calls `flags` when it loads (`text`), and
by code that has no RepliBuild to ask: the build's check that the library loads
at all, and the wrapper of a library with no metadata (`inline`).

An open asks for `RTLD_DEEPBIND`: the library's calls out of itself are
answered by the libraries it was linked with first, and by the rest of the
process after them, as in a C program. Without it the process is asked first,
and Julia is in it: `libopenlibm`, loaded when Julia starts, answers `expf`,
`pow` and the rest of `<math.h>` in place of the system's `libm.so.6`. Its
results differ in the last digit for some arguments, and it sets no `errno`.

**Not where something stands in front of the C library's allocator**
(`interposer`): jemalloc or tcmalloc through `LD_PRELOAD`, one linked into the
program, a sanitizer's runtime. The flag would hide it from the library and from
nothing else: the C library's own `strdup` calls it still, so
`free(strdup(s))` in the library hands one allocator's memory to the other and
the process aborts. There the library is opened without the flag, shares the
process's allocator, and gets Julia's math functions. `flags` warns once.

**The first open of a file decides**: glibc fixes the order when it maps the
library (and every dependency it maps with it), and a later open with other
flags does not change it. So one open that leaves the flag out is enough to
bring the other answers back, and anything new that opens a wrapped library
takes its flags from here.

What a caller chooses is who else may use the library's own symbols and when
its imports are looked up:

- `:process` (`RTLD_GLOBAL`): a library opened later finds them: a library
  linked without naming this one, an ahead-of-time Tier 1 slice.
- `:own` (`RTLD_LOCAL`): only through the handle, and through a library that
  names this one as a dependency.
- `now = true` (`RTLD_NOW`): a symbol nothing defines is an error of the open,
  not of the first call that needs it.

A platform without the flag ignores it.
"""
module LibraryOpen

import Base.Libc.Libdl

# Where the process finds `malloc`, when that is not the C library's: the loader
# is asked, so how it got in front does not matter. The program's own handle (a
# null name) and not the default one, which searches from the caller, and the
# caller is a precompiled file with an order of its own. Source, because `inline`
# writes it into code that runs without RepliBuild.
const _IN_FRONT = "(() -> begin " * join([
    "Sys.islinux() || return C_NULL",
    "c = Libdl.dlopen(\"libc.so.6\"; throw_error = false)",
    "program = ccall(:dlopen, Ptr{Cvoid}, (Ptr{UInt8}, Cint), C_NULL, 1)",
    "(c === nothing || program == C_NULL) && return C_NULL",
    "theirs = Libdl.dlsym(c, :malloc; throw_error = false)",
    "found = Libdl.dlsym(program, :malloc; throw_error = false)",
    "theirs === nothing || found === nothing || theirs == found ? C_NULL : found"], "; ") * " end)()"

@eval _in_front() = $(Meta.parse(_IN_FRONT))

# The file the code at `p` is in.
function _file_of(p::Ptr{Cvoid})::String
    info = Ref(ntuple(_ -> C_NULL, 4))                  # Dl_info: its first word is the file's name
    ok = ccall(:dladdr, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), p, info)
    (ok == 0 || info[][1] == C_NULL) && return "the program itself"
    return unsafe_string(Ptr{UInt8}(info[][1]))
end

const _LOCK = ReentrantLock()
const _INTERPOSER = Ref{Union{Nothing,String}}(nothing)     # `nothing`: not asked in this process yet

__init__() = (_INTERPOSER[] = nothing)

"""
    interposer() -> String

The file whose `malloc` the process uses in place of the C library's, `""` when
there is none. Asked once per process; a find is warned about then.
"""
function interposer()::String
    lock(_LOCK) do
        known = _INTERPOSER[]
        known === nothing || return known
        p = _in_front()
        found = p == C_NULL ? "" : _file_of(p)
        _INTERPOSER[] = found
        isempty(found) || @warn "The memory allocator of this process is not the C library's: `malloc` is $found. " *
            "Wrapped libraries share it, and so their math functions (`expf`, `pow`, …) are Julia's: results can " *
            "differ from a C program's in the last digit, and a math error sets no `errno`. Without that " *
            "allocator they use the system's."
        return found
    end
end

function _names(scope::Symbol, now::Bool)
    scope === :process || scope === :own ||
        throw(ArgumentError("LibraryOpen: the scope is `:process` or `:own`, not `$(repr(scope))`"))
    return (now ? :RTLD_NOW : :RTLD_LAZY, scope === :process ? :RTLD_GLOBAL : :RTLD_LOCAL)
end

"    flags(scope; now = false)\n\nThe flags for a `Libdl.dlopen` of a wrapped library in this process."
function flags(scope::Symbol; now::Bool = false)
    f = mapreduce(n -> getfield(Libdl, n), |, _names(scope, now))
    return isempty(interposer()) ? f | Libdl.RTLD_DEEPBIND : f
end

"    text(scope; now = false)\n\nJulia source for `flags`, for code that imports RepliBuild: asked when that code runs, not when it is written."
function text(scope::Symbol; now::Bool = false)
    _names(scope, now)
    return "RepliBuild.LibraryOpen.flags($(repr(scope))$(now ? "; now = true" : ""))"
end

"    inline(scope; now = false)\n\nThe same answer as source on one line that needs only `Libdl`, and warns of nothing."
function inline(scope::Symbol; now::Bool = false)
    return join(("Libdl.$n" for n in _names(scope, now)), " | ") *
           " | (" * _IN_FRONT * " == C_NULL ? Libdl.RTLD_DEEPBIND : zero(Libdl.RTLD_DEEPBIND))"
end

end # module LibraryOpen
