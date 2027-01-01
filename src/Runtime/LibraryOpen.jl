"""
    LibraryOpen

The flags a wrapped library is opened with: by the wrapper RepliBuild writes
(`text`), by RepliBuild while that wrapper runs (`flags`), and by the build's
check that it loads at all (`text`).

Every open asks for `RTLD_DEEPBIND`: the library's calls out of itself are
answered by the libraries it was linked with first, and by the rest of the
process after them, as in a C program. Without it the process is asked first,
and Julia is in it: `libopenlibm`, loaded when Julia starts, answers `expf`,
`pow` and the rest of `<math.h>` in place of the system's `libm.so.6`. Its
results differ in the last digit for some arguments, and it sets no `errno`.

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

function _names(scope::Symbol, now::Bool)
    scope === :process || scope === :own ||
        throw(ArgumentError("LibraryOpen: the scope is `:process` or `:own`, not `$(repr(scope))`"))
    return (now ? :RTLD_NOW : :RTLD_LAZY, scope === :process ? :RTLD_GLOBAL : :RTLD_LOCAL, :RTLD_DEEPBIND)
end

"    flags(scope; now = false)\n\nThe flags, for a `Libdl.dlopen` of RepliBuild's own."
flags(scope::Symbol; now::Bool = false) = mapreduce(n -> getfield(Libdl, n), |, _names(scope, now))

"    text(scope; now = false, libdl = \"Libdl\")\n\nThe same flags as Julia source, for code that runs elsewhere. `libdl` is how that code names `Libdl`."
text(scope::Symbol; now::Bool = false, libdl::AbstractString = "Libdl") =
    join(("$libdl.$n" for n in _names(scope, now)), " | ")

end # module LibraryOpen
