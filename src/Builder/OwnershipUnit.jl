# OwnershipUnit.jl — what the compiler says about the C++ types a library
# returns or takes by value and will not copy bytewise.
#
# A `std::vector`, a `std::map`, a `std::unique_ptr`, a class with a
# destructor: C++ builds one where it will live, ends it once, and copies it
# only through its copy constructor. Whether such a type must be ENDED, whether
# it can be COPIED or MOVED, and how big it is are facts only the compiler has:
# a record of one pointer owns memory when its author wrote a destructor, and a
# record with a copy constructor may own nothing. So the build asks. For each
# such type (`FunctionGen.owned_key`) one line of a generated unit,
# `replibuild_own.cpp`, names it and has the compiler state the facts and
# compile three functions into the library:
#
#     replibuild_own_end_<n>(p)          run the destructor on the object at p
#     replibuild_own_copy_<n>(dst, src)  copy-construct at dst from src
#     replibuild_own_move_<n>(dst, src)  move-construct at dst from src
#
# The same shape as the Rust front end's `__rb_drop_<n>` (`RustGlue`), and the
# same rule: never from the type's shape.
#
# A type is NAMED without spelling it wherever a function returns it: the line
# is `decltype` of that function called, with the overload picked by its
# parameter list (the demangled name spells it, qualified). A function's
# mangled name does not carry its return type, and DWARF names a type bare
# (`vector<int, std::allocator<int> >`), which is no C++ spelling. A type taken
# by value is spelled from the demangled parameter list. Up to three
# candidates per type are tried; the first that compiles is the type's row.
#
# A `std::string` a wrapped function takes as a parameter, on a host whose C++
# runtime exports no constructor to build one with (libc++ keeps
# `basic_string(const char*, size_type)` out of its ABI: an inline, ABI-tagged
# member every binary compiles for itself), gets a fourth function on its row
# (`string_keys`):
#
#     replibuild_own_string_<n>(d, p, len)  construct at d from len chars at p
#
# A placement new of the type from `(p, len)`: the overload is the build's
# compiler's to pick, and the constructor its C++ runtime's own.
#
# A type a function takes or returns by value or by `const&`, or a record holds,
# that may be a VIEW of characters (`FunctionGen.text_view_key`:
# `std::string_view`, a library's own) gets a row with two functions more
# (`VIEW_PREAMBLE`):
#
#     replibuild_own_view_<n>(d, p, len)      construct at d a view of len chars at p
#     replibuild_own_viewread_<n>(o, p, len)  where the characters of the view at o are
#                                             (`data()`) and how many (`size()`)
#
# and the compiler states whether the type is such a view (`view_facts`): built
# from `(const char*, size_t)`, read back by `data()` and `size()`, trivially
# copyable and destructible. A wrapper then takes a Julia string there, and gives
# one back for a view the library returns or holds.
#
# A `std::function` the library's surface names, in any position (by value, by
# reference, behind a pointer, returned), gets two more functions on its row
# (`FN_PREAMBLE`, `FunctionGen.std_function_key`):
#
#     replibuild_own_fnmake_<n>(d, call, ctx)        construct at d a function
#                                                    that calls the C function
#                                                    `call` with `ctx`'s holder
#     replibuild_own_fncall_<n>(f, ret, args, e, n)  call the function at f
#
# and the compiler states what its call takes and returns, as numbers in the
# name of a second instantiation (`fn_facts`), so a wrapper never reads a
# signature off a spelling: `RepliBuild.CxxFunctions` is the Julia side.
#
# A type a function takes by value or by a reference, or returns by value or
# by `const&`, that may be an ARRAY (`FunctionGen.array_key`: a `std::vector`)
# gets two more functions on its row (`ARRAY_PREAMBLE`):
#
#     replibuild_own_arrmake_<n>(d, p, len)      construct at d from len elements at p
#     replibuild_own_arrdata_<n>(o, level, out)  where the elements of the object
#                                                at o are, and how many
#
# and the compiler states whether the type is a contiguous array, how many
# levels of arrays it is (a `std::vector` of `std::vector`s is two), what its
# last level holds and whether one can be built from elements (`arr_facts`,
# `arr_leaf`). A wrapper then takes a Julia vector there and returns one:
# `RepliBuild.CxxArrays` is the Julia side.
#
# A type that may be a FIXED array (`FunctionGen.fixed_array_key`: a
# `std::array`), taken or returned in those positions or as the element of
# such an array, gets no function at all: the compiler states whether it is N
# elements of one type in the object itself and nothing else (`fixed_facts`,
# `fixed_leaf`, `FIXED_PREAMBLE`), and a wrapper then takes a Julia `NTuple`
# there, whose bytes those are.
#
# A type a function returns or takes by value that may be a SMART POINTER
# (`may_point`: a `shared_ptr<…>` or `unique_ptr<…>` by name, or a record whose
# declarations have `get()` or `operator->`) gets one more function on its row
# (`PTR_PREAMBLE`):
#
#     replibuild_own_ptr_<n>(o)                 the pointer the object at o stores
#
# and the compiler states whether `operator->` or `get()` gives a pointer to an
# object of a class, and which class (`ptr_facts`, `ptr_types`). A wrapper then
# passes a held one where C++ takes that object (`CxxObjects.points_at!`).
#
# A type a function takes by value, by `const&` or by `&&` that may be a LIST OF
# INITIAL VALUES (`FunctionGen.list_key`: a `std::initializer_list`) gets one more
# function on its row (`LIST_PREAMBLE`):
#
#     replibuild_own_listmake_<n>(d, p, len)    make at d a list of the len elements at p
#
# and the compiler states whether the type is such a list and what its elements
# are (`list_facts`, `list_elems`). A wrapper then takes a Julia vector or tuple
# there: `RepliBuild.CxxArrays.list_arg` is the Julia side.
#
# A type a function takes by value or by a reference, or returns by value or by
# `const&`, that may be any other CONTAINER (`FunctionGen.container_key`: a map, a
# set, a list, an optional, a library's own class with `begin()` and `end()`)
# gets three more functions on its row, and so does each container inside one:
#
#     replibuild_own_ctrwhere_<n>(o, out, cap)       where its elements are
#     replibuild_own_ctrmake_<n>(d, cols, n, which)  one built from elements
#     replibuild_own_ctrassign_<n>(to, from)         one assigned over another
#     replibuild_own_ctrdata_<n>(o, out)             how many, and where a contiguous one's are
#     replibuild_own_ctrfind_<n>(o, key, out, cap)   the element with a key
#
# (OwnershipContainers.jl; `RepliBuild.CxxContainers` is the Julia side.)
#
# One whose elements have no address (`std::vector<bool>`: going through it gives
# values) gets three others instead, which copy them:
#
#     replibuild_own_valread_<n>(o, from, out, cap)  its elements, copied to out
#     replibuild_own_valmake_<n>(d, cols, n, which)  one built from elements
#     replibuild_own_valassign_<n>(to, from)         one assigned over another
#
# (OwnershipValues.jl; `RepliBuild.CxxContainers` is the Julia side there too.)
#
# A type a function takes by value, by `const&` or by `&&`, or returns by value, that
# may be a VIEW OF ELEMENTS (`FunctionGen.element_view_key`: a `std::span`, a library's
# own) gets an array's row, whose two functions make one over the caller's memory
# and say where its elements are (OwnershipViews.jl; `RepliBuild.CxxViews`).
#
# A type a data member of a library's record has by value that is one of these, a
# string or an atomic gets the row too, once per type, and the function that writes
# one over another where the row has none (OwnershipMembers.jl;
# `RepliBuild.CxxMembers` is the Julia side).
#
# A `std::ostream&` or `std::istream&` parameter (`stream_keys`) gets a row of
# its own kind, which has none of the functions above (`STREAM_PREAMBLE`):
#
#     replibuild_own_strmnew_<n>(p, len)       make a string stream (an input one
#                                              holding a copy of the len bytes at p)
#     replibuild_own_strmbase_<n>(s)           the address of its std::ostream part
#     replibuild_own_strmdata_<n>(s, p, len)   where the bytes written to it are
#     replibuild_own_strmclear_<n>(s)          forget them
#     replibuild_own_strmend_<n>(s)            end it
#
# and the compiler states whether the type is the narrow standard stream
# (`strm_facts`). A wrapper then takes a Julia `IO` there:
# `RepliBuild.CxxStreams` is the Julia side.
#
# A smart pointer a function takes gets one function per smart pointer to a derived
# class a wrapper may hold, which makes the one from the other as C++ does
# (OwnershipConversions.jl):
#
#     replibuild_own_conv_<n>(dst, src, take)  build at dst from the one at src
#
# The facts are read off the unit's own IR: each row explicitly instantiates
# `replibuild_force::own_facts<n, size, align, flags>()`, whose mangled name
# holds the four numbers. No variable is written, so nothing here reaches the
# metadata's globals, and the helper templates are in `replibuild_force`, the
# namespace the extraction already keeps out of the library's records and
# functions.
#
# Loaded after IRGen: which types these are is `FunctionGen`'s answer.
# `Compiler.compile_project` runs this as its step 4d.

module OwnershipUnit

import ..Compiler
import ..JLCSIRGenerator

const FG = JLCSIRGenerator.FunctionGen

"The prefix of the three functions a row compiles; `extract_symbols_from_binary` keeps it out of the API."
const HELPER_PREFIX = "replibuild_own_"
"How many ways of naming one type the unit tries."
const MAX_CANDIDATES = 3
# The rank of a type written by its own name (`own_name`): after every way
# that names it through a declaration.
const OWN_NAME_RANK = 9

# What a row's `flags` say (`replibuild_force::own<T>::flags` in the preamble).
const ENDS      = 0x01   # not trivially destructible: something must run its destructor
const COPYABLE  = 0x02   # copy-constructible from here
const MOVABLE   = 0x04   # move-constructible from here
const BITWISE   = 0x08   # trivially copyable: its bytes are the object
const REFERENCE = 0x10   # the line named a reference, not an object

helper(kind::AbstractString, id::Integer) = string(HELPER_PREFIX, kind, "_", id)

"The kinds of function a row compiles: the three every row has, the string builder a `string` row adds, the two a `function` row adds, the builder and the reader a `view` row adds, the two an `array` row adds, the pointer reader a `pointer` row adds, the list maker a `list` row adds, the ones a `container` row adds, and the three a `values` row adds. A `stream` and a `cell` row have functions of their own instead. A member's row compiles one more where it writes the type (`row_sets`), and one only a member has for text or a smart pointer has no other than that and the pointer reader."
row_helpers(r) = (_kind_helpers(r)..., (s = row_sets(r); s === :text ? ("settext",) : s === :object ? ("setobj",) : ())...)
_kind_helpers(r) = row_kind(r) === :conversion ? ("conv",) :
                 row_kind(r) === :stream ? STREAM_HELPERS :
                 row_kind(r) === :cell ? CELL_HELPERS :
                 row_kind(r) in (:seen, :tuple) || _seen_fixed(r) ? () :
                 (row_kind(r) === :pointer && get(r, "member_only", false) == true) ? ("ptr",) :
                 get(r, "string", false) == true ? ("end", "copy", "move", "string") :
                 get(r, "function", false) == true ? ("end", "copy", "move", "fnmake", "fncall") :
                 get(r, "view", false) == true ? ("end", "copy", "move", "view", "viewread") :
                 get(r, "array", false) == true ? ("end", "copy", "move", "arrmake", "arrdata") :
                 row_kind(r) === :list ? ("end", "copy", "move", "listmake") :
                 row_kind(r) === :values ? ("end", "copy", "move", "valread", "valmake", "valassign") :
                 row_kind(r) === :container ? ("end", "copy", "move", "ctrwhere", "ctrmake", "ctrassign", "ctrdata", "ctrfind") :
                 row_kind(r) === :pointer ? ("end", "copy", "move", "ptr") :
                 row_kind(r) === :exception ? ("excas",) :
                 row_kind(r) === :text ? ("end", "copy", "move", "textmake", "textread") :
                 row_kind(r) === :texts ? ("textmany", "textscan") :
                 ("end", "copy", "move")

"Which macro a row is written with (`unit_text`), and which functions it compiles (`row_helpers`): a row is the first of `conversion` (one function and no type of its own, `OwnershipConversions.jl`), `exception` (which has none of the three every other row has, `ExceptionRows.jl`), `tuple` (which has no function at all, `OwnershipTuples.jl`), `string`, `function`, `view`, `array`, `fixed`, `list`, `values`, `container`, `cell`, `seen`, `text`, `texts`, `pointer` it is marked, else plain."
row_kind(r) = get(r, "conversion", false) == true ? :conversion :
              get(r, "exception", false) == true ? :exception :
              get(r, "tuple", false) == true ? :tuple :
              get(r, "string", false) == true ? :string :
              get(r, "function", false) == true ? :function :
              get(r, "view", false) == true ? :view :
              get(r, "array", false) == true ? :array :
              get(r, "fixed", false) == true ? :fixed :
              get(r, "list", false) == true ? :list :
              get(r, "stream", false) == true ? :stream :
              get(r, "values", false) == true ? :values :
              get(r, "container", false) == true ? :container :
              get(r, "cell", false) == true ? :cell :
              get(r, "seen", false) == true ? :seen :
              get(r, "text", false) == true ? :text :
              get(r, "texts", false) == true ? :texts :
              get(r, "pointer", false) == true ? :pointer : :plain

# A fixed array only a member is: its row states facts and compiles no function.
_seen_fixed(r) = row_kind(r) === :fixed && get(r, "member_only", false) == true

"Whether a row states what the compiler says about a fixed array (`FIXED_PREAMBLE`): its own type's (a `fixed` row), or its leaf's (an `array` row whose elements may be one, `leaf_fixed`)."
states_fixed(r) = row_kind(r) === :fixed || (row_kind(r) === :array && get(r, "leaf_fixed", false) == true)

"""
The convention a `function` row's two functions and its context follow
(`FN_PREAMBLE`): what `fnmake` and `fncall` take, the context's three words, the
C function a made `std::function` calls, and what a code in the facts means.
The unit states it in each row's facts and `RepliBuild.CxxFunctions` refuses
a wrapper written for another, since the same words would be read wrong.
Change any of those and this number changes with it.
"""
const FN_VERSION = 2

"""
The convention an `array` row's two functions follow (`ARRAY_PREAMBLE`): what
`arrmake` and `arrdata` take, what the elements of a level of arrays are handed
over as (`arr_in`), and what the facts' flags and codes mean. The unit states
it in each row's facts and `RepliBuild.CxxArrays` serves the numbers it knows
(`CxxArrays.SERVED`). Change any of those and this number changes with it.
"""
const ARRAY_VERSION = 1

"""
What a fixed array's facts mean (`FIXED_PREAMBLE`): the codes' order and
what a kind number says. The unit states it in each row's facts, and
GeneratorCpp reads only the numbers it knows (`_fixed_described`). Change
either and this number changes with it.
"""
const FIXED_VERSION = 1

"""
The convention a `list` row's function and facts follow (`LIST_PREAMBLE`): what
`listmake` takes and answers, and what the facts' flags and codes mean. The unit
states it in each row's facts and `RepliBuild.CxxArrays` serves the numbers it
knows (`CxxArrays.LIST_SERVED`). Change any of those and this number changes
with it.
"""
const LIST_VERSION = 1

"""
The convention a `stream` row's five functions follow (`STREAM_PREAMBLE`):
what each takes and returns, and what the facts' flags mean. The unit states it
in each row's facts and `RepliBuild.CxxStreams` serves the numbers it knows
(`CxxStreams.SERVED`). Change any of those and this number changes with it.
"""
const STREAM_VERSION = 1

"The string streams' own classes, which a `stream` row can also describe (`STRING_STREAM_PREAMBLE`)."
const STRING_STREAMS = ("std::ostringstream", "std::istringstream")

"The functions a `stream` row compiles, in place of the ones every other row has."
const STREAM_HELPERS = ("strmnew", "strmbase", "strmdata", "strmclear", "strmend")

include("OwnershipContainers.jl")
include("OwnershipValues.jl")
include("OwnershipMembers.jl")
include("OwnershipViews.jl")
include("OwnershipTuples.jl")
include("OwnershipLosses.jl")
include("OwnershipTexts.jl")
include("OwnershipConversions.jl")

# A smart pointer by name: what the standard library calls one.
const SMART_POINTER_NAME = r"^(?:::)?(?:std::)?(?:__1::)?(?:shared_ptr|unique_ptr)<"

"""
    may_point(key, record_abi; demangle) -> Bool

Whether the type filed under `key` may be a smart pointer, so that its row
asks the compiler (`PTR_PREAMBLE`): a `shared_ptr<…>` or `unique_ptr<…>` by
name, or a record whose public declarations (`record_abi[key]["methods"]`)
include `get()` or `operator->()`. The name, or the declaration, only
nominates: the compiler says whether either gives a pointer to an object of a
class.
"""
function may_point(key::AbstractString, record_abi; demangle = Compiler._demangle)
    occursin(SMART_POINTER_NAME, key) && return true
    entry = get(record_abi, key, nothing)
    entry isa AbstractDict || return false
    for row in get(entry, "methods", Any[])
        row isa AbstractDict || continue
        String(get(row, "accessibility", "public")) == "public" || continue
        sym = String(get(row, "symbol", ""))
        isempty(sym) && continue
        dm = demangle(sym)
        dm === nothing && continue
        occursin(r"::(?:get|operator->)\(\)(?:\s*const)?(?:\s*&&?)?$", String(dm)) && return true
    end
    return false
end

"""
    string_keys(functions, record_abi) -> Vector{String}

The `std::basic_string<char>` types whose row also compiles a function that
builds one from characters (`replibuild_own_string_<n>`), sorted: a type a
function of `functions` takes as a `std::string` parameter
(`FunctionGen.string_param_key`: by `const&` or by value, the positions a
wrapper builds one for), whose recorded constructor no image the wrapper can
reach exports (`string_layout`'s `constructor_bound` is `false`, which
`Compiler._mark_string_constructors!` asks of the library and the C++
runtime), or for which the build recorded none at all (`constructor` is
`nothing`: a string with an allocator of its own, whose constructor takes
that allocator and is never called with a stand-in for it). Where the
constructor is found (libstdc++ exports its own), where the build could not
look, in metadata from before constructors were recorded, and for a wide
string, nothing.
"""
function string_keys(functions, record_abi)
    out = Set{String}()
    for f in functions
        f isa AbstractDict || continue
        for p in get(f, "parameters", Any[])
            p isa AbstractDict || continue
            key = FG.string_param_key(String(get(p, "c_type", "")), record_abi)
            key === nothing && continue
            entry = record_abi[key]
            lay = entry isa AbstractDict ? get(entry, "string_layout", nothing) : nothing
            (lay isa AbstractDict && get(lay, "char_type", nothing) == "char") || continue
            (get(lay, "constructor_bound", nothing) === false ||
             (haskey(lay, "constructor") && lay["constructor"] === nothing)) || continue
            push!(out, String(key))
        end
    end
    return sort!(collect(out))
end

"""
    function_spelling(demangled) -> Union{Nothing,NamedTuple}

How the unit names a demangled function that has no class or namespace in
front of its name (`operator*(btMatrix3x3 const&, btMatrix3x3 const&)`,
`make_points(int)`): `(name, parameters)`. `nothing` for anything
`Compiler._method_spelling` reads (a name with `::`), a function template (its
demangling opens with a return type), an ABI tag, or a variadic list.
"""
function function_spelling(demangled::AbstractString)
    s = String(strip(demangled))
    endswith(s, ")") || return nothing
    depth = 0
    open = 0
    i = lastindex(s)
    while i >= firstindex(s)
        c = s[i]
        if c == ')'
            depth += 1
        elseif c == '('
            depth -= 1
            if depth == 0
                open = i
                break
            end
        end
        i = prevind(s, i)
    end
    open <= firstindex(s) && return nothing
    name = String(strip(s[1:prevind(s, open)]))
    inner = strip(s[nextind(s, open):prevind(s, lastindex(s))])
    (isempty(name) || occursin("::", name) || occursin("[abi:", name) || occursin('<', name)) && return nothing
    # `operator new`, `operator delete[]` and a conversion operator hold a
    # space; any other space before the name is a return type.
    (occursin(' ', name) && !startswith(name, "operator")) && return nothing
    params = isempty(inner) ? String[] : String[String(p) for p in Compiler._split_depth0_commas(inner)]
    any(p -> occursin("...", p) || occursin("(anonymous namespace)", p) || occursin("lambda", p) ||
             occursin("[abi:", p) || occursin("{", p) || isempty(p), params) && return nothing
    return (name = name, parameters = params)
end

# A demangled parameter the unit can write as a type: nothing local, unnamed
# or tagged.
_spellable(t::AbstractString) = !(isempty(t) || occursin("(anonymous namespace)", t) || occursin("lambda", t) ||
                                  occursin("[abi:", t) || occursin("{", t) || occursin("unnamed", t) ||
                                  occursin("...", t))

# The header the C++ standard puts each of its names in. A type written by
# its own name (a parameter's spelling, or `own_name`) needs the header that
# declares it, and a library whose functions no header declares gives none.
# A name not listed gets no header: its row then does not compile and is
# skipped with the compiler's message, as any other.
const STD_HEADERS = Dict{String,String}(
    "vector" => "<vector>", "deque" => "<deque>", "list" => "<list>", "forward_list" => "<forward_list>",
    "map" => "<map>", "multimap" => "<map>", "set" => "<set>", "multiset" => "<set>",
    "unordered_map" => "<unordered_map>", "unordered_multimap" => "<unordered_map>",
    "unordered_set" => "<unordered_set>", "unordered_multiset" => "<unordered_set>",
    "array" => "<array>", "queue" => "<queue>", "priority_queue" => "<queue>", "stack" => "<stack>",
    "basic_string" => "<string>", "char_traits" => "<string>", "string" => "<string>", "wstring" => "<string>",
    "basic_string_view" => "<string_view>", "string_view" => "<string_view>",
    "shared_ptr" => "<memory>", "unique_ptr" => "<memory>", "weak_ptr" => "<memory>",
    "allocator" => "<memory>", "default_delete" => "<memory>",
    "function" => "<functional>", "less" => "<functional>", "greater" => "<functional>",
    "equal_to" => "<functional>", "hash" => "<functional>", "reference_wrapper" => "<functional>",
    "pair" => "<utility>", "tuple" => "<tuple>", "optional" => "<optional>", "nullopt_t" => "<optional>",
    "variant" => "<variant>", "monostate" => "<variant>", "any" => "<any>",
    "complex" => "<complex>", "bitset" => "<bitset>", "span" => "<span>", "valarray" => "<valarray>",
    "initializer_list" => "<initializer_list>", "byte" => "<cstddef>",
    "filesystem" => "<filesystem>", "chrono" => "<chrono>", "ratio" => "<ratio>",
    "atomic" => "<atomic>", "mutex" => "<mutex>", "thread" => "<thread>",
    "future" => "<future>", "promise" => "<future>", "shared_future" => "<future>",
    "exception_ptr" => "<exception>", "error_code" => "<system_error>", "error_condition" => "<system_error>",
    "basic_regex" => "<regex>", "locale" => "<locale>", "type_index" => "<typeindex>",
    "basic_ostream" => "<ostream>", "basic_istream" => "<istream>", "basic_iostream" => "<istream>",
    "basic_stringstream" => "<sstream>", "basic_ostringstream" => "<sstream>",
    "basic_istringstream" => "<sstream>", "basic_stringbuf" => "<sstream>",
    "basic_ifstream" => "<fstream>", "basic_ofstream" => "<fstream>", "basic_fstream" => "<fstream>")

"""
    std_headers(expr) -> Vector{String}

The standard headers the names under `std::` in the C++ type `expr` are
declared in (`STD_HEADERS`), sorted: every segment of every `std::a::b` chain
is looked up, so `std::filesystem::path` and `std::__cxx11::basic_string`
both find theirs.
"""
function std_headers(expr::AbstractString)
    out = Set{String}()
    for m in eachmatch(r"\bstd::([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)", String(expr))
        for seg in split(m.captures[1], "::")
            h = get(STD_HEADERS, String(seg), nothing)
            h === nothing || push!(out, h)
        end
    end
    return sort!(collect(out))
end

"""
    own_name(key, c_type, structs, record_abi) -> nothing | (spelled, toolchain)

The type filed under `key`, written by its own name: the scope its
definition was read in, then the name (`std::vector<int, std::allocator<int>
>`). `nothing` where the build does not know the scope, where two scopes
declare the name, and for a name no unit can write (a lambda, an unnamed
type, a local one). `toolchain` says the definition is not the project's.

The compile still judges the line: a spelling that names nothing is a row
that does not compile, and one that names another type is a size other than
DWARF's (`checked!`).
"""
function own_name(key::AbstractString, c_type::AbstractString, structs, record_abi)
    def = get(structs, key, nothing)
    scope = nothing
    toolchain = true
    if def isa AbstractDict
        get(def, "conflict", false) == true && return nothing
        scope = get(def, "scope", nothing)
        toolchain = get(def, "toolchain", false) == true
    end
    if scope === nothing
        for cand in FG._scope_suffixes(FG._strip_top_cv(String(c_type)))
            facts = get(record_abi, cand, nothing)
            facts isa AbstractDict || continue
            (get(facts, "conflict", false) == true || get(facts, "scope_ambiguous", false) == true) && return nothing
            scope = get(facts, "scope", nothing)
            break
        end
    end
    scope isa AbstractString || return nothing
    spelled = isempty(scope) ? String(key) : String(scope) * "::" * String(key)
    _spellable(spelled) || return nothing
    return (spelled, toolchain)
end

# A demangled parameter written as the type it takes by value: one `&` and
# the `const` beside it cut (`std::string_view const&`, `const T&`).
function _value_spelling(t::AbstractString)
    s = String(strip(t))
    endswith(s, "&") && !endswith(s, "&&") && (s = String(strip(chop(s))))
    s = replace(s, r"\s+const$" => "")
    s = replace(s, r"^const\s+" => "")
    return String(strip(s))
end

"""
    _record_headers(decl_files, template_headers) -> Vector{String}

The headers a line naming a record includes: the headers among its
`decl_files` (`Compiler._inline_ctor_headers_of`), and `[types]
template_headers` where one of them is the templates unit
(`replibuild_templates.cpp`). An instance that unit's explicit instantiation
made is declared there, by the DWARF, and nowhere else: `mini::Named<std::string>`
has the unit as its only `decl_files` entry, so it had no header, its line did
not compile ("use of undeclared identifier"), and every function returning it
by value gave back a copy of its bytes that nothing ended (nlohmann's
`basic_json`). The recipe names the template's headers for exactly these
types, and the templates unit is written under them. The rule is
`Compiler._record_unit_headers`, which the forced unit's plans ask too; given
the record's `struct_definitions` entry, it also takes the headers its members
are defined in outside the class (yaml-cpp's `YAML::Node`: `node/node.h`, its
destructor in `node/impl.h`).
"""
_record_headers(def, template_headers)::Vector{String} = Compiler._record_unit_headers(def, template_headers)

"The bytes DWARF gives the record filed under `key`, or `nothing`: what the compiler's `sizeof` is checked against."
function _dwarf_bytes(key::AbstractString, c_type::AbstractString, structs, record_abi)
    def = get(structs, key, nothing)
    if def isa AbstractDict
        n = FG._parse_num(get(def, "byte_size", nothing))
        (n !== nothing && n > 0) && return Int(n)
    end
    for cand in FG._scope_suffixes(FG._strip_top_cv(String(c_type)))
        facts = get(record_abi, cand, nothing)
        facts isa AbstractDict || continue
        get(facts, "conflict", false) == true && return nothing
        n = FG._parse_num(get(facts, "byte_size", nothing))
        (n !== nothing && n > 0) && return Int(n)
    end
    return nothing
end

"""
    plan(functions, structs, record_abi; demangle) -> Dict

The types the unit asks the compiler about, from one extraction's metadata:
`candidates`, one row per way of naming a type (`id`, `key`, `expr`, the C++
type expression of its line, `headers`, `from`, and `bytes`, DWARF's size for
the type when it gives one), sorted by key and then by preference, at most
`MAX_CANDIDATES` per key; and `skipped`, a `key` nothing can name with its
`reason`.

A key (`FunctionGen.owned_key`) comes from a function's by-value return or
from a by-value parameter. In order of preference a type is named by:

  1. the return of a member function whose class a header declares
     (`decltype` of the member, the overload picked by its parameters);
  2. a by-value parameter's own spelling in a demangled name;
  3. the return of a function no class declares, which only the umbrella
     headers (`[wrap] shim_headers`) can have declared;
  4. its own name under the scope its definition was read in (`own_name`),
     which needs no declaration of any function: the one way for a library
     whose functions no header declares. Always among the candidates, last.

A line that writes a type by name (2 and 4) also gets the standard headers
its `std::` names are declared in (`std_headers`). A record the templates unit
instantiated (`[types] templates`) is declared there by the DWARF and in no
header: its lines get `template_headers`, the recipe's `[types]
template_headers` (`_record_headers`).

Passed over: a pure virtual row (no definition to name), a constructor or
destructor (no return), and for the return route a default-argument entry
point, whose name is the member's with fewer parameters than any overload
takes.

`strings` (`string_keys`): the keys whose rows also build a string from
characters. Every candidate of such a key is marked `string`, and a key no
function crosses by value (a `std::string` taken by `const&` alone) is named
the fourth way, by its own name; one that cannot be is skipped with why.

A type that may be a view of characters (`FunctionGen.text_view_key`: a
parameter by value or by `const&`) has a key too, named by the parameter's
spelling with its `const&` cut, or by its own name, and marked `view`; one
nothing crosses by value in the sense above (a view is its bytes, so nearly
every one) is `view_only`: the row exists for the builder alone (`checked!`).

A `std::function` (`FunctionGen.std_function_key`) has a key in EVERY
position, not only by value: taken by reference, returned behind a pointer.
Its candidates are named the same ways, the declarator left on (the row cuts
it, `fn_of`), and marked `function`; one nothing else names is written
`std::` and its DWARF name, which the compile judges like any other line. A
key is a SPELLING, and one type can have two: a function whose parameters the
DWARF did not give is described from its demangled name, which writes
`std::function<int (int)>` where the DWARF writes `function<int (int)>`. A
candidate of a key no DWARF signature spells is marked `inferred`, and the
compiler says which keys are one type (`merged`).

A type that may be an array (`FunctionGen.array_key`: a parameter by value
or by a reference, `const` or not, a return by value or by `const&`) has a key
in those positions, named the same ways with the reference left on (the row cuts it,
`arr_of`), and marked `array`, with `array_key`, the name its answers are
filed under; one nothing crosses by value is `array_only`: the row exists for
its two functions alone (`checked!`). A `vector<…>` no declaration names is
written `std::` and its DWARF name. One whose spelling names an `array<…>` is
also marked `leaf_fixed`: its row states what the compiler says about its
leaf (`FIXED_PREAMBLE`).

A type that may be a fixed array (`FunctionGen.fixed_array_key`: an `array<…>`
in the same positions) has a key there the same way, marked `fixed`, with
`fixed_key`, the name its answers are filed under, and `fixed_only` when
nothing crosses it by value in the sense above (a `std::array` of plain data
never does): the row exists for its facts alone. An `array<…>` no declaration
names is written `std::` and its DWARF name.

A type that may be a list of initial values (`FunctionGen.list_key`: an
`initializer_list<…>` a parameter takes by value, by `const&` or by `&&`) has a
key there the same way, marked `list`, with `list_key`, the name its answers
are filed under, and `list_only` when nothing crosses it by value in the sense
above (a list is its bytes, so none does): the row exists for its function
alone. Where its elements are strings of `char` by name
(`FunctionGen.list_string_element`) the string has a key too, named by the
list's own spelling and marked `string` (and `list_string`): the function that
builds one from characters, which the elements are built with. Where they are
lists themselves the inner list has a key of its own, at every depth, and where
they are a class (`FunctionGen.list_class_element`) the class has one, marked
`list_elem` when nothing crosses it by value: the row by which each element is
copied and ended, filed apart from `types` (`metadata`). A key that
signatures spell in more than one scope (a library's own `initializer_list<int>`
beside the standard one) is two types under one name, and is skipped.

A type that may be any other container (`FunctionGen.container_key`: a standard
one by its name, a library's own by its declarations) has a key in the same
positions as an array, marked `container`, with `container_key`, the name its
answers are filed under, and `container_only` when nothing crosses it by value in
the sense above. What is inside one gets rows once the compiler has said what
that is (`add_parts!`). So has a `std::pair` or `std::tuple` a list of initial
values holds (`FunctionGen.list_tuple_element`).

A type that may be text of another kind (`FunctionGen.text_key`: a wide string, a path, a
class of the library's that owns its characters) has a key in the same positions, marked
`text`, with `text_key`, the name its answers are filed under, and `text_only` when nothing
crosses it by value in the sense above. An array or a list whose elements may be views of
characters gets a `texts` row beside its own (`_add_text_element_rows!`).

An array or a standard container a parameter names by a pointer and no function
crosses otherwise (`FunctionGen.pointed_container`) has a row too, the last asked
about: a Julia value is never converted there, and the row is what a module makes an
object to pass with (`std_vector_std_string()`).

A type that may be a smart pointer (`may_point`) and is none of the above is
marked `pointer`: its row also states what `operator->` or `get()` points at
(`PTR_PREAMBLE`). It has a row only where something else gives it one (a
function returns or takes it by value, or `pointers` names it: `OverrideUnit`
gives one an object Julia implements): any other is never held.

What the data members of the library's records hold by value (a container, a string, a
smart pointer, an atomic) is asked about last (`_add_member_rows!`): a type with a row
keeps it, any other gets one marked `member_only`. `elsewhere` has the records a linked
library defines, whose members are its own wrapper's.

A pair or a tuple by value, by a reference or as a member (`tuple_key`) has a row of facts
beside whatever row its type has (`_add_tuple_rows!`).
"""
function plan(functions, structs, record_abi; demangle = Compiler._demangle, strings = String[],
              template_headers = String[], pointers = Tuple{String,String,Vector{String}}[],
              elsewhere = Dict{String,Any}())
    # A declared member's symbol => the record that declares it.
    owner = Dict{String,String}()
    for name in sort!(collect(String, keys(record_abi)))
        entry = record_abi[name]
        entry isa AbstractDict || continue
        for row in get(entry, "methods", Any[])
            row isa AbstractDict || continue
            sym = String(get(row, "symbol", ""))
            isempty(sym) || get!(owner, sym, name)
        end
    end
    headers_of(rec) = begin
        def = rec === nothing ? nothing : get(structs, rec, nothing)
        def isa AbstractDict ? _record_headers(def, template_headers) : String[]
    end

    # What a line that writes a type by name has to include: the headers of
    # the project's records its identifiers name (a record's leading
    # identifier => its headers), and the standard ones (`std_headers`).
    lead_headers = Dict{String,Vector{String}}()
    for name in sort!(collect(String, keys(structs)))
        def = structs[name]
        (def isa AbstractDict && get(def, "toolchain", false) != true) || continue
        hs = headers_of(name)
        isempty(hs) && continue
        m = match(r"^[A-Za-z_][A-Za-z0-9_]*", name)
        m === nothing || append!(get!(() -> String[], lead_headers, String(m.match)), hs)
    end
    named_headers(spelled) = begin
        hs = String[]
        for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", String(spelled))
            append!(hs, get(lead_headers, String(m.match), String[]))
        end
        unique(vcat(hs, std_headers(spelled)))
    end

    found = Dict{String,Vector{Dict{String,Any}}}()
    bytes = Dict{String,Union{Nothing,Int}}()
    function add!(key, c_type, ret, rank, expr, headers, from)
        haskey(bytes, key) || (bytes[key] = _dwarf_bytes(key, c_type, structs, record_abi))
        push!(get!(found, key, Dict{String,Any}[]),
              Dict{String,Any}("key" => key, "rank" => rank, "expr" => expr,
                               "headers" => headers, "from" => from,
                               "c_type" => String(c_type), "ret" => ret))
        return
    end
    unnamed = Dict{String,String}()      # key => why no line could name it
    fn_set = Set{String}()               # the keys that name a std::function, in any position
    view_set = Set{String}()             # the keys that may be a view of characters
    arr_keys = Dict{String,String}()     # a key that may be an array => the name its answers are filed under
    fixed_keys = Dict{String,String}()   # a key that may be a fixed array => the name its answers are filed under
    list_keys = Dict{String,String}()    # a key that may be a list of initial values => the name its answers are filed under
    ctr_keys = Dict{String,String}()     # a key that may be any other container => the name its answers are filed under
    elem_views = Set{String}()           # the keys that may be a view of elements
    text_keys = Dict{String,String}()    # a key that may be text of another kind => the name its answers are filed under
    list_strings = Set{String}()         # the keys of strings such a list holds
    list_elems_of = Set{String}()        # the keys of classes such a list holds
    list_scopes = Dict{String,Set{String}}()   # such a key => the scopes signatures spell its type in
    by_value = Set{String}()             # the keys some function crosses by value
    behind = Any[]                       # the containers a parameter points at: (key, spelling, headers, from, inferred)
    # The keys a signature read from the DWARF spells. One only a demangled
    # name spells (`parameters_source: inferred`) is that name's spelling of a
    # type the DWARF may spell another way: `std::function<int (int)>` beside
    # `function<int (int)>` (`merged`).
    dwarf_spelled = Set{String}()

    # What a list of initial values holds, filed under `lkey` and written
    # `written` (`nothing` where it cannot be): its string, its class, or the
    # list inside it and what that one holds.
    function nominate_elements!(lkey, written, headers, from)
        spelled = written === nothing ? nothing : FG.list_element(written)
        file!(key) = spelled === nothing ?
            (get!(unnamed, key, "its spelling as $from cannot be written in a unit"); nothing) :
            add!(key, key, false, isempty(headers) ? 2 : 1, spelled, unique(vcat(headers, named_headers(spelled))), from)
        inner = FG.list_inner(lkey)
        ekey = inner === nothing ? FG.list_string_element(lkey) : nothing
        ckey = inner === nothing && ekey === nothing ? FG.list_class_element(lkey, structs, record_abi) : nothing
        if inner !== nothing
            get!(list_keys, inner, inner)
            scope_seen!(inner, spelled)
            file!(inner)
            nominate_elements!(inner, spelled, headers, "the elements of " * from)
        elseif ekey !== nothing
            push!(list_strings, ekey)
            file!(ekey)
        elseif ckey !== nothing
            push!(list_elems_of, ckey)
            file!(ckey)
        end
        # A pair or a tuple is built from a Julia one: a container's row.
        tkey = FG.list_tuple_element(lkey)
        if tkey !== nothing && ckey === nothing
            get!(ctr_keys, tkey, tkey)
            file!(tkey)
        end
        return
    end
    scope_seen!(key, spelled) = begin
        sm = spelled === nothing ? nothing : match(r"^(?:const\s+)?([\w:]*?)initializer_list<", strip(spelled))
        sm === nothing || push!(get!(() -> Set{String}(), list_scopes, key), String(sm.captures[1]))
        nothing
    end

    rows = Any[f for f in functions if f isa AbstractDict]
    sort!(rows; by = f -> String(get(f, "mangled", "")))
    for f in rows
        Compiler._is_vtable_only(f) && continue
        mangled = String(get(f, "mangled", ""))
        isempty(mangled) && continue
        dm = get(f, "demangled", nothing)
        dm === nothing && (dm = demangle(mangled))
        dm === nothing && continue
        dm = String(dm)
        isempty(dm) && continue
        # An ABI tag (`chain[abi:cxx11](int)`: the function returns a tagged
        # type) is part of the symbol, never of the name a unit writes.
        named = replace(dm, r"\[abi:[^\]]*\]" => "")
        sp = Compiler._method_spelling(named)
        fs = sp === nothing ? function_spelling(named) : nothing
        rec = get(owner, mangled, nothing)
        headers = headers_of(rec)
        dparams = sp !== nothing ? sp.parameters : fs !== nothing ? fs.parameters : nothing

        # The return.
        ret_c = String(get(get(f, "return_type", Dict()), "c_type", "void"))
        rkey = FG.owned_key(ret_c, structs, record_abi; ret = true)
        # A `std::function` returned by reference or behind a pointer crosses
        # nothing by value; its row is named by the same function, and filed
        # under the type itself.
        rkey === nothing || push!(by_value, rkey)
        let fkey = FG.std_function_key(ret_c)
            if fkey !== nothing
                rkey === nothing && ((rkey, ret_c) = (fkey, fkey))
                push!(fn_set, rkey)
            end
        end
        # An array returned by value or by a reference (one that is not `const` is
        # the library's own, read where it is: `CxxElements`): the row is named by
        # the same function, and filed under the type itself.
        let akey = FG.array_key(ret_c)
            if akey !== nothing && FG.array_position(ret_c) in (:value, :const_ref, :ref)
                rkey === nothing && ((rkey, ret_c) = (akey, akey))
                get!(arr_keys, rkey, akey)
            end
        end
        # A fixed array returned by value or by `const&`, the same way.
        let xkey = FG.fixed_array_key(ret_c)
            if xkey !== nothing && FG.array_position(ret_c) in (:value, :const_ref)
                rkey === nothing && ((rkey, ret_c) = (xkey, xkey))
                get!(fixed_keys, rkey, xkey)
            end
        end
        # Text of another kind returned by value or by `const&` (`FunctionGen.text_key`).
        # (A wide view stays the struct it is.)
        let tkey = _text_nominee(ret_c, structs, record_abi)
            if tkey !== nothing && !startswith(tkey, "basic_string_view<") && FG.array_position(ret_c) in (:value, :const_ref)
                rkey === nothing && ((rkey, ret_c) = (tkey, tkey))
                get!(text_keys, rkey, tkey)
            end
        end
        # A view of characters returned by value or by `const&`, which a wrapper
        # reads into a string. (A type C++ returns through an address owns
        # something, and is none.) The line names the type without the reference.
        view_ref = false
        if rkey === nothing
            let vkey = _view_nominee(ret_c, structs, record_abi)
                if vkey !== nothing
                    view_ref = FG.array_position(ret_c) !== :value
                    (rkey, ret_c) = (vkey, vkey)
                    push!(view_set, vkey)
                end
            end
        end
        named_return(expr) = view_ref ? "typename std::remove_cv<typename std::remove_reference<$expr>::type>::type" : expr
        # A view of elements returned by value, the same way.
        if rkey === nothing && FG.array_position(ret_c) === :value
            let ekey = _elem_view_nominee(ret_c, structs, record_abi)
                ekey === nothing || ((rkey, ret_c) = (ekey, ekey); push!(elem_views, ekey))
            end
        end
        # Any other container returned by value or by a reference, the same way.
        let ckey = FG.container_key(ret_c, record_abi)
            if ckey !== nothing && FG.array_position(ret_c) in (:value, :const_ref, :ref) && !may_point(ckey, record_abi; demangle)
                rkey === nothing && ((rkey, ret_c) = (ckey, ckey))
                get!(ctr_keys, rkey, ckey)
            end
        end
        if rkey !== nothing
            String(get(f, "return_type_source", "dwarf")) == "inferred" || push!(dwarf_spelled, rkey)
            shim = haskey(f, "default_arguments")
            if sp !== nothing && !sp.structor && !shim
                args = join(sp.parameters, ", ")
                expr = if isempty(sp.ref)
                    "decltype(replibuild_force::own_args<$args>::$(sp.isconst ? "mc" : "m")(&$(sp.type)::$(sp.name)))"
                else
                    # A ref-qualified member is no argument of `own_args`:
                    # the type of a call of it instead.
                    vals = join(("std::declval<$a>()" for a in sp.parameters), ", ")
                    "decltype(std::declval<$(sp.isconst ? "const " : "")$(sp.type)$(sp.ref)>().$(sp.name)($vals))"
                end
                add!(rkey, ret_c, true, isempty(headers) ? 2 : 0, named_return(expr), headers, "$mangled returns it")
            elseif fs !== nothing && !shim
                args = join(fs.parameters, ", ")
                add!(rkey, ret_c, true, 3, named_return("decltype(replibuild_force::own_args<$args>::m(&::$(fs.name)))"), String[],
                     "$mangled returns it")
            else
                get!(unnamed, rkey, "no function the unit can name returns it ($dm)")
            end
        end

        # The by-value parameters, matched to the demangled list by position.
        params = Any[p for p in get(f, "parameters", Any[]) if p isa AbstractDict]
        (!isempty(params) && String(get(params[1], "name", "")) == "this") && popfirst!(params)
        for (i, p) in enumerate(params)
            pc = String(get(p, "c_type", ""))
            pkey = FG.owned_key(pc, structs, record_abi)
            pkey === nothing || push!(by_value, pkey)
            let fkey = FG.std_function_key(pc)
                if fkey !== nothing
                    pkey === nothing && ((pkey, pc) = (fkey, fkey))
                    push!(fn_set, pkey)
                end
            end
            # A type that may be a view of characters, by value or by
            # `const&`: filed under the type itself, and written without the
            # reference.
            is_view = false
            let vkey = _view_nominee(pc, structs, record_abi)
                if vkey !== nothing && (pkey === nothing || pkey == vkey)
                    pkey === nothing && ((pkey, pc) = (vkey, vkey))
                    push!(view_set, pkey)
                    is_view = true
                end
            end
            # A type that may be an array, by value or by a reference (one
            # that is not `const` is an out-parameter, which is built from
            # the caller's elements and read back): filed under the type
            # itself; its line keeps the reference, which the row cuts.
            let akey = FG.array_key(pc)
                if akey !== nothing && FG.array_position(pc) in (:value, :const_ref, :rvalue_ref, :ref)
                    pkey === nothing && ((pkey, pc) = (akey, akey))
                    get!(arr_keys, pkey, akey)
                end
            end
            # A fixed array, by value or by any reference, the same way.
            let xkey = FG.fixed_array_key(pc)
                if xkey !== nothing && FG.array_position(pc) in (:value, :const_ref, :rvalue_ref, :ref)
                    pkey === nothing && ((pkey, pc) = (xkey, xkey))
                    get!(fixed_keys, pkey, xkey)
                end
            end
            # Text of another kind, by value or by any reference, the same way.
            let tkey = _text_nominee(pc, structs, record_abi)
                if tkey !== nothing && FG.array_position(pc) in (:value, :const_ref, :rvalue_ref, :ref)
                    pkey === nothing && ((pkey, pc) = (tkey, tkey))
                    get!(text_keys, pkey, tkey)
                end
            end
            # A view of elements, by value, by `const&` or by `&&`, the same way.
            if pkey === nothing && FG.array_position(pc) in (:value, :const_ref, :rvalue_ref)
                let ekey = _elem_view_nominee(pc, structs, record_abi)
                    ekey === nothing || ((pkey, pc) = (ekey, ekey); push!(elem_views, ekey))
                end
            end
            # Any other container, by value or by any reference, the same way.
            let ckey = FG.container_key(pc, record_abi)
                if ckey !== nothing && FG.array_position(pc) in (:value, :const_ref, :rvalue_ref, :ref) &&
                   !may_point(ckey, record_abi; demangle)
                    pkey === nothing && ((pkey, pc) = (ckey, ckey))
                    get!(ctr_keys, pkey, ckey)
                end
            end
            # A list of initial values, by value, by `const&` or by `&&`: filed
            # under the type itself, and written without a `const&`.
            is_list = false
            let lkey = FG.list_key(pc)
                if lkey !== nothing && FG.array_position(pc) in (:value, :const_ref, :rvalue_ref)
                    pkey === nothing && ((pkey, pc) = (lkey, lkey))
                    get!(list_keys, pkey, lkey)
                    is_list = true
                    written = dparams !== nothing && length(dparams) == length(params) ? String(dparams[i]) : nothing
                    scope_seen!(pkey, written)
                    # ...and what it holds, named by the list's spelling.
                    nominate_elements!(lkey, written !== nothing && _spellable(written) ? written : nothing, headers,
                                       "the elements of parameter $i of $mangled")
                end
            end
            if pkey === nothing
                ckey = FG.pointed_container(pc)
                (ckey !== nothing && dparams !== nothing && length(dparams) == length(params) && endswith(dparams[i], "*")) &&
                    push!(behind, (ckey, _value_spelling(chop(String(dparams[i]))), headers, "parameter $i of $mangled",
                                   String(get(f, "parameters_source", "dwarf")) == "inferred"))
                continue
            end
            String(get(f, "parameters_source", "dwarf")) == "inferred" || push!(dwarf_spelled, pkey)
            if dparams !== nothing && length(dparams) == length(params) && _spellable(dparams[i])
                spelled = (is_view || is_list) ? _value_spelling(String(dparams[i])) : String(dparams[i])
                add!(pkey, pc, false, isempty(headers) ? 2 : 1, spelled,
                     unique(vcat(headers, named_headers(spelled))), "parameter $i of $mangled")
            else
                get!(unnamed, pkey, "its spelling in $dm cannot be written in a unit")
            end
        end
    end

    # The debug information names a type without its scope, so a library's own
    # `initializer_list<int>` beside the standard one is one key for two
    # types. Nothing at a parameter then says which it is: neither is asked
    # about, and both stay what they were.
    for (key, scopes) in list_scopes
        (length(scopes) > 1 && !(key in by_value)) || continue
        delete!(found, key)
        delete!(list_keys, key)
        unnamed[key] = "several C++ types of this library have that name (" *
                       join(("`$(sc)initializer_list`" for sc in sort!(collect(scopes))), ", ") * ")"
    end

    # The smart pointers something else needs a row for (`pointers`: key,
    # spelling, headers): one the functions above cross only by reference.
    for (key, spelled, headers) in pointers
        haskey(found, key) || add!(key, key, false, 2, spelled, unique(vcat(headers, std_headers(spelled))), "an object Julia implements")
    end

    # The containers a pointer alone names. One the functions above cross has its row,
    # which is left as it is.
    pointed = Set{String}()
    for (key, spelled, headers, from, inferred) in behind
        ((haskey(found, key) && !(key in pointed)) || !_spellable(spelled)) && continue
        push!(pointed, key)
        inferred || push!(dwarf_spelled, key)
        get!(FG.array_key(key) === nothing ? ctr_keys : arr_keys, key, key)
        add!(key, key, false, isempty(headers) ? 2 : 1, spelled, unique(vcat(headers, named_headers(spelled))), from)
    end

    # The type's own name, for every key: the headers are its own where the
    # project declares it in one, and what its spelling names. A string a
    # function takes only by `const&` crosses nothing by value, and is named
    # here alone.
    string_set = union!(Set{String}(String(k) for k in strings), list_strings)
    for key in sort!(unique(vcat(collect(String, keys(found)), collect(String, keys(unnamed)),
                                 collect(String, string_set))))
        # (Two types under one name, above: the name says neither.)
        length(get(list_scopes, key, ())) > 1 && !haskey(found, key) && continue
        c_type = haskey(found, key) ? String(found[key][1]["c_type"]) : key
        named = own_name(key, c_type, structs, record_abi)
        # A `std::function` no function crosses by value has no scope on
        # record: the standard one is in `std`, and the compile says whether
        # the line named one (`checked!`).
        if named === nothing && key in fn_set
            spelled = startswith(key, "function<") ? "std::" * key : String(key)
            _spellable(spelled) && (named = (spelled, true))
        end
        # The standard view taken by `const&` alone has no scope on record
        # either: it is in `std`, and the compile judges the line. (Its name has
        # its traits; fmt's `basic_string_view<char>` is not the standard one,
        # and nothing here says where it is.)
        if named === nothing && key in view_set && occursin(r"^basic_string_view<.*\bchar_traits<", key)
            spelled = "std::" * key
            _spellable(spelled) && (named = (spelled, true))
        end
        # A `vector<…>` taken by reference alone has none either, and an
        # `array<…>` nothing laid out has none.
        if named === nothing && haskey(arr_keys, key)
            spelled = startswith(key, "vector<") ? "std::" * key : String(key)
            _spellable(spelled) && (named = (spelled, true))
        end
        if named === nothing && key in elem_views
            spelled = startswith(key, "span<") ? "std::" * key : String(key)
            _spellable(spelled) && (named = (spelled, true))
        end
        if named === nothing && haskey(fixed_keys, key)
            spelled = startswith(key, "array<") ? "std::" * key : String(key)
            _spellable(spelled) && (named = (spelled, true))
        end
        # A container nothing crosses by value likewise. (One that crosses has its
        # scope on record, or the build could not tell which type it is.)
        if named === nothing && haskey(ctr_keys, key) && !(key in by_value)
            spelled = FG.is_std_container_name(key) ? "std::" * key : String(key)
            _spellable(spelled) && (named = (spelled, true))
        end
        if named === nothing && haskey(list_keys, key)
            spelled = startswith(key, "initializer_list<") ? "std::" * key : String(key)
            _spellable(spelled) && (named = (spelled, true))
        end
        if named === nothing
            (key in string_set && !haskey(found, key)) &&
                get!(unnamed, key, "no line can name it: the scope its definition was read in is not known")
            continue
        end
        (spelled, toolchain) = named
        hs = toolchain ? String[] : headers_of(key)
        add!(key, c_type, haskey(found, key) ? found[key][1]["ret"] : true, OWN_NAME_RANK, spelled,
             unique(vcat(hs, named_headers(spelled))), "its own name")
    end

    candidates = Dict{String,Any}[]
    for key in sort!(collect(keys(found)))
        ways = found[key]
        # One line per distinct expression, best first. The type's own name
        # is kept beside the `MAX_CANDIDATES` best of the others: it is the
        # one line that needs no function declared.
        sort!(ways; by = w -> (w["rank"], w["from"]))
        seen = Dict{String,Dict{String,Any}}()
        kept = 0
        for w in ways
            # The same expression reached another way is the same line: it
            # takes the headers of both.
            if haskey(seen, w["expr"])
                first_way = seen[w["expr"]]
                first_way["headers"] = unique(vcat(first_way["headers"], w["headers"]))
                continue
            end
            (kept >= MAX_CANDIDATES && w["rank"] != OWN_NAME_RANK) && continue
            seen[w["expr"]] = w
            w["rank"] == OWN_NAME_RANK || (kept += 1)
            w["id"] = length(candidates)
            w["bytes"] = bytes[key]
            key in string_set && (w["string"] = true)
            key in list_strings && (w["list_string"] = true)
            # A class some list holds and nothing crosses by value: the row is
            # there to copy and end the elements (`metadata`'s `elements`).
            # Not a `std::function` some signature names: its entry is in
            # `types` already, with how one is called.
            (key in list_elems_of && !(key in by_value) && !(key in fn_set)) && (w["list_elem"] = true)
            if key in fn_set
                w["function"] = true
                # Named only as a std::function: with no by-value crossing,
                # the row exists for its two functions alone (`checked!`).
                key in by_value || (w["function_only"] = true)
                key in dwarf_spelled || (w["inferred"] = true)
            end
            if key in view_set
                w["view"] = true
                # Named only as a view: with no by-value crossing the row
                # exists for its builder alone (`checked!`).
                key in by_value || (w["view_only"] = true)
            end
            if haskey(arr_keys, key)
                w["array"] = true
                w["array_key"] = arr_keys[key]
                # Named only as an array: with no by-value crossing the row
                # exists for its two functions alone (`checked!`).
                key in by_value || (w["array_only"] = true)
                # Its elements may be a fixed array (`std::vector<std::array<
                # double, 2>>`): the row also states what the compiler says
                # about its leaf (`FIXED_PREAMBLE`). Nominated by the name, as
                # the array itself is.
                occursin(r"\barray<", key) && (w["leaf_fixed"] = true)
            end
            if haskey(fixed_keys, key)
                w["fixed"] = true
                w["fixed_key"] = fixed_keys[key]
                # Named only as a fixed array: with no by-value crossing the
                # row exists for its facts alone (`checked!`).
                key in by_value || (w["fixed_only"] = true)
            end
            if haskey(list_keys, key)
                w["list"] = true
                w["list_key"] = list_keys[key]
                # Named only as a list: with no by-value crossing the row
                # exists for its function alone (`checked!`).
                key in by_value || (w["list_only"] = true)
            end
            # (A class C++ passes by reference owns something: no view.)
            (key in elem_views && !(key in by_value)) && _mark_elem_view!(w, key)
            if haskey(ctr_keys, key) && get(w, "elem_view", false) != true
                w["container"] = true
                w["container_key"] = ctr_keys[key]
                # Named only as a container: with no by-value crossing the row
                # exists for its three functions alone (`checked!`).
                key in by_value || (w["container_only"] = true)
            end
            haskey(text_keys, key) && _mark_text!(w, text_keys[key], !(key in by_value))
            # A smart pointer (`may_point`): its row also asks what it points at.
            row_kind(w) === :plain && may_point(key, record_abi; demangle) && (w["pointer"] = true)
            push!(candidates, w)
        end
    end
    # The header of a standard container defines the allocator its name
    # spells, so an array's line (and a list's, and its string's) leaves
    # `<memory>` to a line that names what only it declares: under
    # `-fstandalone-debug` every type of a header the unit includes reaches
    # the library's debug information, and from there the wrapper. (Once the
    # lines are merged: one reached two ways has the headers of both.)
    for w in candidates
        (get(w, "array", false) == true || get(w, "list", false) == true || get(w, "list_string", false) == true ||
         get(w, "container", false) == true || get(w, "text", false) == true) || continue
        (any(h -> startswith(h, "<") && !(h in ("<memory>", "<initializer_list>")), w["headers"]) &&
         !occursin(r"\b(?:shared_ptr|unique_ptr|weak_ptr|default_delete)\b", String(w["expr"]))) &&
            (w["headers"] = String[h for h in w["headers"] if h != "<memory>"])
    end
    skipped = Dict{String,Any}[Dict{String,Any}("key" => k, "reason" => unnamed[k])
                               for k in sort!(collect(keys(unnamed))) if !haskey(found, k)]
    _add_stream_rows!(candidates, skipped, rows, structs, record_abi, demangle,
                      f -> headers_of(get(owner, String(get(f, "mangled", "")), nothing)), named_headers)
    _add_member_rows!(candidates, skipped, structs, record_abi, demangle, headers_of, named_headers, elsewhere)
    _add_tuple_rows!(candidates, skipped, rows, structs, record_abi, demangle,
                     f -> headers_of(get(owner, String(get(f, "mangled", "")), nothing)), headers_of, named_headers, elsewhere)
    _add_text_element_rows!(candidates, structs, record_abi)
    # ...and the smart pointers made from one to a derived class.
    return _add_conversions!(Dict{String,Any}("candidates" => candidates, "skipped" => skipped), rows, structs, record_abi, demangle,
                             f -> headers_of(get(owner, String(get(f, "mangled", "")), nothing)), named_headers,
                             String[String(p[1]) for p in pointers])
end

# ── Streams ──────────────────────────────────────────────────────────────────

# What a `stream` row's key begins with, so that it is never a type's key: a
# row for a stream describes no object the wrapper holds, and a type it could
# not describe is the metadata's `not_streams`, never its `skipped`.
const _STREAM_KEY = "stream "

# `std::basic_ostream<char, std::char_traits<char> >` as C++ abbreviates it,
# with an inline namespace of the standard library's (`std::__1::`) cut.
function _stream_spelling(t::AbstractString)::String
    s = String(strip(t))
    m = match(r"^std::(?:__\w+::)?basic_([io])stream<char(?:, ?std::(?:__\w+::)?char_traits<char> ?)?>$", s)
    m !== nothing && return "std::$(m.captures[1])stream"
    m = match(r"^std::__\w+::([io]stream)$", s)
    m !== nothing && return "std::$(m.captures[1])"
    # ...and the string streams, whose third argument is the allocator.
    c = raw"std::(?:__\w+::)?"
    m = match(Regex("^$(c)(?:basic_([io])stringstream<char(?:, ?$(c)char_traits<char> ?(?:, ?$(c)allocator<char> ?)?)?>|([io])stringstream)\$"), s)
    return m === nothing ? s : "std::$(something(m.captures[1], m.captures[2]))stringstream"
end

"""
    stream_keys(func, structs, record_abi; demangle) -> Vector{Tuple{Int,String,Bool}}

The parameters of `func` (its row in the metadata) that MAY be a standard
stream a Julia `IO` is taken for: `(position, key, asked)`, the position in
`func["parameters"]`, and the type's name in the metadata's `ownership`
(`streams`, `not_streams`). The build and GeneratorCpp both ask this, so the
two agree on the positions.

A name nominates, and nothing more: a parameter by a reference that is not
`const` to a `basic_…stream<…>`, in any namespace. `asked` is whether the
build puts the type to its compiler: `basic_ostream` and `basic_istream`, and
the string streams' own classes, which are what a wrapper makes (those by a
`const` reference too), whose answer is the `streams` entry, or the reason in
`not_streams`. Any other `basic_…stream` (`std::ofstream&`: a stream of a
derived class, which a string stream is not) is never asked and never taken.

The key is how the function's demangled name spells the type, `std::ostream`,
`std::basic_ostream<wchar_t, std::char_traits<wchar_t> >`,
`lib::basic_ostream<char>`: the DWARF gives all but the first two one bare
name, and a library's own class must not take the standard one's answer. Where
the name carries no parameter list (C linkage) it is the scope the type's
definition was read in, else `std::`, which the compile judges.
"""
function stream_keys(func, structs, record_abi; demangle = Compiler._demangle)::Vector{Tuple{Int,String,Bool}}
    out = Tuple{Int,String,Bool}[]
    raw = get(func, "parameters", Any[])
    hits = Tuple{Int,String,String,Bool}[]        # position, name in its scope, C type, asked
    for (i, p) in enumerate(raw)
        p isa AbstractDict || continue
        c = String(strip(String(get(p, "c_type", ""))))
        (endswith(c, "&") && !endswith(c, "&&") && occursin("stream", c)) || continue
        c = String(strip(chop(c)))
        occursin(r"[*&(\[]", FG._outside_template_args(c)) && continue
        by_const = occursin(r"^const\s|\sconst$", c)
        c = _without_const(c)
        for cand in FG._scope_suffixes(c)
            m = match(r"^(?:basic_(\w*)stream(?:<|$)|std::([io](?:string)?)stream$)", cand)
            m === nothing && continue
            asked = m.captures[2] !== nothing || m.captures[1] in ("o", "i", "ostring", "istring")
            # (`const` on any other stream is no position a wrapper fills.)
            by_const && !(asked && endswith(something(m.captures...), "string")) && break
            push!(hits, (i, String(cand), c, asked))
            break
        end
    end
    isempty(hits) && return out
    spelled = _demangled_parameters(func, demangle)
    # The positions the demangled list spells: not the object, nor what the
    # compiler adds after it (a VTT).
    written = Int[i for (i, p) in enumerate(raw)
                  if !(p isa AbstractDict && (String(get(p, "name", "")) == "this" || get(p, "artificial", false) == true))]
    for (i, cand, c, asked) in hits
        k = findfirst(==(i), written)
        name = nothing
        if spelled !== nothing && k !== nothing && length(spelled) == length(written)
            d = String(strip(spelled[k]))
            endswith(d, "&") && !endswith(d, "&&") && (name = _without_const(String(strip(chop(d)))))
        end
        if name === nothing
            own = own_name(cand, c, structs, record_abi)
            name = own !== nothing ? own[1] : occursin("::", FG._outside_template_args(c)) ? c : "std::" * cand
        end
        push!(out, (i, _stream_spelling(name), asked))
    end
    return out
end

_without_const(t::AbstractString) = String(strip(replace(String(t), r"^const\s+|\s*\bconst$" => "")))

# The parameters of `func` as its demangled name spells them, or `nothing`.
function _demangled_parameters(func, demangle)
    dm = get(func, "demangled", nothing)
    (dm === nothing || !occursin('(', String(dm))) && (dm = demangle(String(get(func, "mangled", ""))))
    dm === nothing && return nothing
    d = String(dm)
    (open, _) = Compiler._param_list_paren(d)
    open == 0 && return nothing
    close = Compiler._matching_paren(d, open)
    close == 0 && return nothing
    inner = strip(d[nextind(d, open):prevind(d, close)])
    return (isempty(inner) || inner == "void") ? String[] : String[String(x) for x in Compiler._split_depth0_commas(inner)]
end

"Why a parameter that is some other `basic_…stream` takes no Julia `IO`."
const NOT_ASKED_STREAM = "it is not `std::ostream` or `std::istream` itself, nor a string stream: a function that takes this class needs " *
                         "an object of it, which a stream made for a Julia `IO` is not"

"Why a type the build asked about is no stream a Julia `IO` is taken for (`checked!`)."
const NOT_A_STREAM = "the build's compiler says it is none of the standard library's streams of `char` a string " *
                     "stream passes for (`std::ostream`, `std::istream`, `std::ostringstream`, `std::istringstream`)"

# One `stream` row per type the functions name (`stream_keys`), after every
# other row, in key order; a type never asked about is skipped with why. Both
# standard streams get a row where either is named, since a module that takes
# one makes lasting ones of both kinds.
function _add_stream_rows!(candidates, skipped, functions, structs, record_abi, demangle, owner_headers, named_headers)
    asked = Dict{String,Tuple{Vector{String},String}}()       # type => (headers, from)
    for f in functions
        Compiler._is_vtable_only(f) && continue
        for (i, name, ask) in stream_keys(f, structs, record_abi; demangle)
            from = "parameter $i of $(get(f, "mangled", ""))"
            if !ask
                any(s -> s["key"] == _STREAM_KEY * name, skipped) ||
                    push!(skipped, Dict{String,Any}("key" => _STREAM_KEY * name, "reason" => NOT_ASKED_STREAM))
            elseif startswith(name, "std::")
                # Declared by the block's own header (`STREAM_PREAMBLE`).
                get!(asked, name, (String[], from))
            else
                (hs, first_from) = get!(asked, name, (String[], from))
                asked[name] = (unique(vcat(hs, owner_headers(f), named_headers(name))), first_from)
            end
        end
    end
    if any(name -> haskey(asked, name), ("std::ostream", "std::istream", STRING_STREAMS...))
        for name in ("std::istream", "std::ostream")
            get!(asked, name, (String[], "the maker of a stream that lasts"))
        end
    end
    for name in sort!(collect(keys(asked)))
        if !_spellable(name)
            push!(skipped, Dict{String,Any}("key" => _STREAM_KEY * name, "reason" => "its name cannot be written in a unit"))
            continue
        end
        (hs, from) = asked[name]
        push!(candidates, Dict{String,Any}("key" => _STREAM_KEY * name, "stream" => true, "expr" => name,
                                           "headers" => hs, "from" => from, "rank" => 0, "c_type" => name,
                                           "ret" => false, "id" => length(candidates), "bytes" => nothing))
    end
    return nothing
end

"""
The C++ a unit with a `stream` row (`stream_keys`) adds after the other blocks,
and only such a unit, so that every other unit's text is what it was: whether
the type is the standard library's output or input stream of `char`, and the
five functions that make a string stream a wrapper passes for one.

The type is judged by the compiler, never by its name: `strm<T>` has functions
that do anything only for `std::ostream` and `std::istream` themselves, so a
library's own `basic_ostream`, and a stream of wide characters, state flags 0.
The object is C++'s own from first to last: it is allocated and freed here, and
Julia has its address, the address of its stream part (a string stream converts
to it, which is this block's compile), and, for an output stream, where the
characters written so far are and how many. Those are the object's own copy of
them (`text`), good until the next call on the object. No layout of a stream or
of a string is read in Julia, and no `std::string` crosses.
"""
const STREAM_PREAMBLE = raw"""
// ── A string stream, passed where C++ takes a std::ostream& or std::istream& ──
// (see OwnershipUnit.STREAM_PREAMBLE; convention 1)
// `make(p, n)`: a new stream, an input one holding a copy of the n bytes at p;
// null when that threw. `base(s)`: its std::ostream (std::istream) part.
// `data(s, p, n)`: the bytes written to it so far; `clear(s)`: forget them,
// and any error state. 0 when done, 1 when it threw, 2 where T has no such
// thing. `end(s)`: delete it. `strm_facts<n, version, flags>` is instantiated
// so that its NAME says which stream T is: 1 output, 2 input, 0 neither.
#include <cstddef>
#include <sstream>

namespace replibuild_force {

template <class T> struct strm {
    enum : unsigned long long { flags = 0 };
    static void* make(const char*, std::size_t) { return nullptr; }
    static void* base(void*) { return nullptr; }
    static int data(void*, const char**, std::size_t*) { return 2; }
    static int clear(void*) { return 2; }
    static void end(void*) {}
};
struct strm_out { std::ostringstream s; std::string text; };
template <> struct strm<std::ostream> {
    enum : unsigned long long { flags = 1 };
    static void* make(const char*, std::size_t) { return new strm_out(); }
    static void* base(void* s) { return static_cast<std::ostream*>(&static_cast<strm_out*>(s)->s); }
    static int data(void* s, const char** p, std::size_t* n) {
        strm_out* o = static_cast<strm_out*>(s);
        o->text = o->s.str();
        *p = o->text.data();
        *n = o->text.size();
        return 0;
    }
    static int clear(void* s) {
        strm_out* o = static_cast<strm_out*>(s);
        o->s.str(std::string());
        o->s.clear();
        o->text = std::string();
        return 0;
    }
    static void end(void* s) { delete static_cast<strm_out*>(s); }
};
template <> struct strm<std::istream> {
    enum : unsigned long long { flags = 2 };
    static void* make(const char* p, std::size_t n) { return new std::istringstream(n ? std::string(p, n) : std::string()); }
    static void* base(void* s) { return static_cast<std::istream*>(static_cast<std::istringstream*>(s)); }
    static int data(void*, const char**, std::size_t*) { return 2; }
    static int clear(void*) { return 2; }
    static void end(void* s) { delete static_cast<std::istringstream*>(s); }
};

template <unsigned long long N, unsigned long long Version, unsigned long long Flags> void strm_facts() {}

}  // namespace replibuild_force

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#  define RB_OWN_CATCH_NULL catch (...) { return nullptr; }
#else
#  define RB_OWN_CATCH_NULL
#endif

#define RB_OWN_STREAM_ROW(n, ...) \
    template void replibuild_force::strm_facts<n, 1, replibuild_force::strm<__VA_ARGS__>::flags>(); \
    extern "C" { \
    RB_OWN_EXPORT void* replibuild_own_strmnew_##n(const char* p, std::size_t len) { \
        RB_OWN_TRY { return replibuild_force::strm<__VA_ARGS__>::make(p, len); } RB_OWN_CATCH_NULL } \
    RB_OWN_EXPORT void* replibuild_own_strmbase_##n(void* s) { return replibuild_force::strm<__VA_ARGS__>::base(s); } \
    RB_OWN_EXPORT int replibuild_own_strmdata_##n(void* s, const char** p, std::size_t* len) { \
        RB_OWN_TRY { return replibuild_force::strm<__VA_ARGS__>::data(s, p, len); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_strmclear_##n(void* s) { \
        RB_OWN_TRY { return replibuild_force::strm<__VA_ARGS__>::clear(s); } RB_OWN_CATCH } \
    RB_OWN_EXPORT void replibuild_own_strmend_##n(void* s) { replibuild_force::strm<__VA_ARGS__>::end(s); } }
"""

"""
The C++ a unit adds after `STREAM_PREAMBLE` where a `stream` row is for a string
stream's own class (`STRING_STREAMS`), and only such a unit: `strm<T>` for the
two, whose object is the one the base class's row makes and whose `base` is the
string stream itself. Every other function is the base class's, so a stream made
by either row is one object to both, and the convention is the same.
"""
const STRING_STREAM_PREAMBLE = raw"""
// The string stream itself, where C++ takes a std::ostringstream& or
// std::istringstream& (see OwnershipUnit.STRING_STREAM_PREAMBLE).
namespace replibuild_force {

template <> struct strm<std::ostringstream> : strm<std::ostream> {
    static void* base(void* s) { return &static_cast<strm_out*>(s)->s; }
};
template <> struct strm<std::istringstream> : strm<std::istream> {
    static void* base(void* s) { return static_cast<std::istringstream*>(s); }
};

}  // namespace replibuild_force
"""

"""
    strm_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `stream` row id: `(version, flags)`, read off
the mangled names of the `replibuild_force::strm_facts<n, version, flags>`
instantiations it defines (`STREAM_PREAMBLE`).
"""
function strm_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :flags),Tuple{Int,Int}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force10strm_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing && continue
        out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]), flags = parse(Int, m.captures[3]))
    end
    return out
end

# What a `stream` row's flags say (`strm<T>::flags` in `STREAM_PREAMBLE`).
const STREAM_OUT = 0x01   # the row's type is std::ostream, or std::ostringstream
const STREAM_IN  = 0x02   # the row's type is std::istream, or std::istringstream

# Why a `stream` row is refused, or `nothing` with its answer on the row.
function _stream_refusal!(r::AbstractDict, stated, defined)::Union{Nothing,String}
    f = get(stated, Int(r["id"]), nothing)
    (f === nothing || f.version != STREAM_VERSION) && return "the compiled unit states nothing for it"
    all(k -> helper(k, Int(r["id"])) in defined, STREAM_HELPERS) || return "the compiled unit does not define its functions"
    f.flags in (STREAM_OUT, STREAM_IN) || return NOT_A_STREAM
    r["input"] = f.flags == STREAM_IN
    return nothing
end

"""
    stream_metadata(plan) -> (streams, not_streams)

The `streams` and `not_streams` of the metadata's `ownership`: per type
(`stream_keys`) the compiler says is a standard stream, the convention's
`version`, whether it is `input`, its row's `id` and the names of its five
functions; and the types named like one that take no Julia `IO`, each with the
reason, sorted.
"""
function stream_metadata(plan::AbstractDict)
    streams = Dict{String,Any}()
    for r in get(plan, "rows", Any[])
        (row_kind(r) === :stream && haskey(r, "input")) || continue
        id = Int(r["id"])
        streams[String(chopprefix(String(r["key"]), _STREAM_KEY))] = Dict{String,Any}(
            "version" => STREAM_VERSION, "input" => r["input"], "id" => id, "from" => String(r["from"]),
            "new_symbol" => helper("strmnew", id), "base_symbol" => helper("strmbase", id),
            "data_symbol" => helper("strmdata", id), "clear_symbol" => helper("strmclear", id),
            "end_symbol" => helper("strmend", id))
    end
    not_streams = sort!(Dict{String,Any}[Dict{String,Any}("key" => String(chopprefix(String(s["key"]), _STREAM_KEY)),
                                                          "reason" => String(s["reason"]))
                                         for s in get(plan, "skipped", Any[]) if _is_stream_key(s["key"])];
                        by = s -> s["key"])
    return (streams, not_streams)
end
_is_stream_key(key) = startswith(String(key), _STREAM_KEY)

"The C++ in front of the rows: the helper that names a function's return type, and what a row compiles."
const PREAMBLE = raw"""
// ── What the compiler says about a type (see OwnershipUnit.jl) ──────────────
// Never called from C++. `own_args<A...>::m(&T::f)` is the return type of the
// member, or function, taking exactly (A...), and `mc` of the `const` member:
// a mangled name does not carry it. `own<T>` ends, copies and moves a T, the
// last two only where T can be; `own_facts<n, size, align, flags>` is
// instantiated so that its NAME states the numbers. In `replibuild_force`,
// with the other generated units' helpers, which the extraction keeps out of
// the library's records and functions. C++11.
#include <new>
#include <type_traits>
#include <utility>

#if defined(_WIN32)
#  define RB_OWN_EXPORT __attribute__((used)) __declspec(dllexport)
#else
#  define RB_OWN_EXPORT __attribute__((used, visibility("default")))
#endif
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#  define RB_OWN_TRY try
#  define RB_OWN_CATCH catch (...) { return 1; }
#else
#  define RB_OWN_TRY
#  define RB_OWN_CATCH
#endif

namespace replibuild_force {

template <class... A> struct own_args {
    template <class R, class C> static R m(R (C::*)(A...));
    template <class R>          static R m(R (*)(A...));
    template <class R, class C> static R mc(R (C::*)(A...) const);
};

template <class T> struct own {
    typedef typename std::remove_cv<T>::type V;
    static void end(void* p) { static_cast<V*>(p)->~V(); }
    static int copy_(std::true_type, void* d, const void* s) { ::new (d) V(*static_cast<const V*>(s)); return 0; }
    static int copy_(std::false_type, void*, const void*) { return 2; }
    static int copy(void* d, const void* s) { RB_OWN_TRY { return copy_(std::is_copy_constructible<V>(), d, s); } RB_OWN_CATCH }
    static int move_(std::true_type, void* d, void* s) { ::new (d) V(static_cast<V&&>(*static_cast<V*>(s))); return 0; }
    static int move_(std::false_type, void*, void*) { return 2; }
    static int move(void* d, void* s) { RB_OWN_TRY { return move_(std::is_move_constructible<V>(), d, s); } RB_OWN_CATCH }
    enum : unsigned long long {
        flags = (std::is_trivially_destructible<V>::value ? 0ull : 1ull) |
                (std::is_copy_constructible<V>::value ? 2ull : 0ull) |
                (std::is_move_constructible<V>::value ? 4ull : 0ull) |
                (std::is_trivially_copyable<V>::value ? 8ull : 0ull) |
                (std::is_reference<T>::value ? 16ull : 0ull)
    };
};

template <unsigned long long N, unsigned long long Size, unsigned long long Align, unsigned long long Flags>
void own_facts() {}

}  // namespace replibuild_force

#define RB_OWN_ROW(n, ...) \
    template void replibuild_force::own_facts<n, sizeof(replibuild_force::own<__VA_ARGS__>::V), \
                                              alignof(replibuild_force::own<__VA_ARGS__>::V), \
                                              replibuild_force::own<__VA_ARGS__>::flags>(); \
    extern "C" { \
    RB_OWN_EXPORT void replibuild_own_end_##n(void* p) { replibuild_force::own<__VA_ARGS__>::end(p); } \
    RB_OWN_EXPORT int replibuild_own_copy_##n(void* d, const void* s) { return replibuild_force::own<__VA_ARGS__>::copy(d, s); } \
    RB_OWN_EXPORT int replibuild_own_move_##n(void* d, void* s) { return replibuild_force::own<__VA_ARGS__>::move(d, s); } }
"""

"""
The C++ a unit with a `string` row (`string_keys`) adds after the preamble,
and only such a unit: the function that builds a string type from characters,
and the row that compiles it beside the other three. Written apart so that
every other unit's text, and with it the library's debug information, is what
it was.
"""
const STRING_PREAMBLE = raw"""
// ── Building a std::string from characters (see OwnershipUnit.string_keys) ──
// For a string type whose C++ runtime exports no constructor a wrapper could
// call (libc++ keeps `basic_string(const char*, size_type)` out of its ABI).
// A placement new of the type from (p, n): the overload is the compiler's to
// pick. `V(p, n)` makes the string's allocator by default (`basic_string(const
// CharT*, size_type, const Allocator& = Allocator())`), and a type whose
// allocator cannot be made so has no such constructor to call: asking
// `is_constructible` of it instantiates that default argument, a hard error,
// so the question asked is the allocator's. 0 when the object was built; 1
// when its constructor threw; 2 when it has no such constructor. Nothing was
// built unless 0, and the row compiles either way, so the type keeps its other
// three functions.
#include <cstddef>

namespace replibuild_force {

template <class T> struct own_string {
    typedef typename std::remove_cv<T>::type V;
    typedef std::is_default_constructible<typename V::allocator_type> can;
    static int from_(std::true_type, void* d, const char* p, std::size_t n) {
        RB_OWN_TRY { ::new (d) V(p, n); return 0; } RB_OWN_CATCH
    }
    static int from_(std::false_type, void*, const char*, std::size_t) { return 2; }
    static int from(void* d, const char* p, std::size_t n) { return from_(can(), d, p, n); }
};

}  // namespace replibuild_force

#define RB_OWN_STRING_ROW(n, ...) \
    RB_OWN_ROW(n, __VA_ARGS__) \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_string_##n(void* d, const char* p, std::size_t len) { \
        return replibuild_force::own_string<__VA_ARGS__>::from(d, p, len); } }
"""

"""
The C++ a unit with a `view` row (`FunctionGen.text_view_key`) adds after the
preamble, and only such a unit: the question whether a type is a view of
characters, the function that builds one, the function that reads one, and the
row that compiles them beside the other three. Written apart, like
`STRING_PREAMBLE`, so that every other unit's text is what it was.

    int replibuild_own_view_<n>(d, p, len)       a view of the len chars at p, built at d
    int replibuild_own_viewread_<n>(o, p, len)   `data()` and `size()` of the view at o

0: done; 1: it threw; 2: the type is no such view. The reader is what makes the
members' names nobody's business: fmt's view has `data_` and `size_`, libstdc++'s
`_M_str` and `_M_len`.

A view is known by what it has, never by its name: `std::string_view`, fmt's
`basic_string_view<char>` and a library's own are one answer. It is built from
a `const char*` and a count, gives them back as `data()` (exactly a `const
char*`: not a view of wide characters, not of raw bytes behind a `void*`) and
`size()`, and is trivially copyable and destructible, so there is nothing to
end and its bytes are the object. A string that owns its characters fails the
last part and is `STRING_PREAMBLE`'s; a plain record of a pointer and a count
has no `data()` and is nobody's view.
"""
const VIEW_PREAMBLE = raw"""
// ── A view of characters, built from a Julia string and read into one ───────
// (see OwnershipUnit.VIEW_PREAMBLE and RepliBuild.StdStrings; convention 2)
// `view_shape<T>::value`: T is built from (const char*, size_t), gives them
// back as data() and size(), and is trivially copyable and destructible.
// `own_view<T>::from` builds one at d and `read` says what the one at o is over,
// or they return 2 where T is no such view; `view_facts<n, version, flags>` is instantiated so that its NAME states the answer.
#include <cstddef>

namespace replibuild_force {

template <class...> struct view_void { typedef void type; };
template <class T> T&& view_val();
template <class T, class = void> struct view_shape { enum : bool { value = false }; };
template <class T> struct view_shape<T, typename view_void<
        decltype(view_val<const T&>().data()),
        decltype(static_cast<std::size_t>(view_val<const T&>().size()))>::type> {
    enum : bool { value = std::is_same<decltype(view_val<const T&>().data()), const char*>::value &&
                          std::is_constructible<T, const char*, std::size_t>::value &&
                          std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value };
};

template <class T> struct own_view {
    typedef typename std::remove_cv<T>::type V;
    typedef std::integral_constant<bool, view_shape<V>::value> is;
    static int from_(std::true_type, void* d, const char* p, std::size_t n) { ::new (d) V(p, n); return 0; }
    static int from_(std::false_type, void*, const char*, std::size_t) { return 2; }
    static int from(void* d, const char* p, std::size_t n) { return from_(is(), d, p, n); }
    static int read_(std::true_type, const void* o, const char** p, std::size_t* n) {
        RB_OWN_TRY {
            const V& v = *static_cast<const V*>(o);
            *p = v.data();
            *n = static_cast<std::size_t>(v.size());
            return 0;
        } RB_OWN_CATCH
    }
    static int read_(std::false_type, const void*, const char**, std::size_t*) { return 2; }
    static int read(const void* o, const char** p, std::size_t* n) { return read_(is(), o, p, n); }
    enum : unsigned long long { flags = view_shape<V>::value ? 1ull : 0ull };
};

template <unsigned long long N, unsigned long long Version, unsigned long long Flags> void view_facts() {}

}  // namespace replibuild_force

#define RB_OWN_VIEW_ROW(n, ...) \
    RB_OWN_ROW(n, __VA_ARGS__) \
    template void replibuild_force::view_facts<n, 2, replibuild_force::own_view<__VA_ARGS__>::flags>(); \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_view_##n(void* d, const char* p, std::size_t len) { \
        return replibuild_force::own_view<__VA_ARGS__>::from(d, p, len); } \
    RB_OWN_EXPORT int replibuild_own_viewread_##n(const void* o, const char** p, std::size_t* len) { \
        return replibuild_force::own_view<__VA_ARGS__>::read(o, p, len); } }
"""

"""
The C++ a unit with a `pointer` row (`may_point`) adds after the preamble, and
only such a unit: the question whether a type is a smart pointer and to what,
the function that reads the pointer one stores, and the row that compiles it
beside the other three. Written apart, like `STRING_PREAMBLE`, so that every
other unit's text is what it was.

A smart pointer is known by what it has, never by its name: `operator->()`
(asked first) or `get()` on an object of the type gives a pointer to an
object of a class or union (`std::shared_ptr<Box>`, `std::unique_ptr<Box>`,
a library's own handle). A `get()` that gives an `int*`, a reference or a
fancy pointer is no smart pointer here. `ptr_facts<n, flags>` states the
answer in its name (1: it is one; 2: found by `get()`, not `operator->`; 4:
the class is `const`), and `ptr_type<n, E>` the class (`void` for none). The
class may be incomplete: nothing asks its size. The unit includes no header
for it.
"""
const PTR_PREAMBLE = raw"""
// ── What a smart pointer points at (see OwnershipUnit.PTR_PREAMBLE) ─────────
// `own_ptr<T>::flags`: 1 when `operator->()` or `get()` on a T gives a pointer
// to an object of a class or union, 2 when it was `get()`, 4 when that class
// is const; `own_ptr<T>::pointee` is the class, `void` for none.
// `ptr_facts<n, flags>` and `ptr_type<n, pointee>` are instantiated so that
// their NAMES state it. `own_ptr<T>::at(o)` is the pointer the object at o
// stores (null for none, or where reading it threw).
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#  define RB_OWN_PTR_GUARD(e) try { return e; } catch (...) { return nullptr; }
#else
#  define RB_OWN_PTR_GUARD(e) return e;
#endif

namespace replibuild_force {

template <class...> struct ptr_void { typedef void type; };
template <class T> T&& ptr_val();
template <class P> struct ptr_target {
    typedef typename std::remove_pointer<P>::type E;
    enum : bool { value = std::is_pointer<P>::value && (std::is_class<E>::value || std::is_union<E>::value) };
};
template <class T, class = void> struct ptr_arrow { enum : bool { value = false }; typedef void E; };
template <class T> struct ptr_arrow<T, typename ptr_void<decltype(ptr_val<T&>().operator->())>::type> {
    typedef decltype(ptr_val<T&>().operator->()) P;
    typedef typename ptr_target<P>::E E;
    enum : bool { value = ptr_target<P>::value };
    static P at(T& o) { return o.operator->(); }
};
template <class T, class = void> struct ptr_get { enum : bool { value = false }; typedef void E; };
template <class T> struct ptr_get<T, typename ptr_void<decltype(ptr_val<T&>().get())>::type> {
    typedef decltype(ptr_val<T&>().get()) P;
    typedef typename ptr_target<P>::E E;
    enum : bool { value = ptr_target<P>::value };
    static P at(T& o) { return o.get(); }
};
template <class T> struct own_ptr {
    typedef typename own<T>::V V;
    typedef std::integral_constant<int, ptr_arrow<V>::value ? 1 : ptr_get<V>::value ? 2 : 0> how;
    typedef typename std::conditional<how::value == 1, typename ptr_arrow<V>::E,
            typename std::conditional<how::value == 2, typename ptr_get<V>::E, void>::type>::type E;
    typedef typename std::remove_cv<E>::type pointee;
    template <class P> static void* bare(P p) { return const_cast<void*>(static_cast<const volatile void*>(p)); }
    static void* at_(std::integral_constant<int, 1>, V& o) { RB_OWN_PTR_GUARD(bare(ptr_arrow<V>::at(o))) }
    static void* at_(std::integral_constant<int, 2>, V& o) { RB_OWN_PTR_GUARD(bare(ptr_get<V>::at(o))) }
    static void* at_(std::integral_constant<int, 0>, V&) { return nullptr; }
    static void* at(void* o) { return at_(how(), *static_cast<V*>(o)); }
    enum : unsigned long long {
        flags = (how::value != 0 ? 1ull : 0ull) | (how::value == 2 ? 2ull : 0ull) |
                (std::is_const<E>::value ? 4ull : 0ull)
    };
};

template <unsigned long long N, unsigned long long Flags> void ptr_facts() {}
template <unsigned long long N, class E> void ptr_type() {}

}  // namespace replibuild_force

#define RB_OWN_PTR_ROW(n, ...) \
    RB_OWN_ROW(n, __VA_ARGS__) \
    template void replibuild_force::ptr_facts<n, replibuild_force::own_ptr<__VA_ARGS__>::flags>(); \
    template void replibuild_force::ptr_type<n, replibuild_force::own_ptr<__VA_ARGS__>::pointee>(); \
    extern "C" { \
    RB_OWN_EXPORT void* replibuild_own_ptr_##n(void* o) { return replibuild_force::own_ptr<__VA_ARGS__>::at(o); } }
"""

"""
The C++ a unit with an `array` row (`FunctionGen.array_key`) adds after the
preamble, and only such a unit: the question whether a type is a contiguous
array and of what, the function that builds one from elements, the one that
says where an object's elements are, and the row that compiles both beside
the other three. Written apart, like `STRING_PREAMBLE`, so that every other
unit's text is what it was.

An array is known by what it has, never by its name. `data()` of a const one
gives a pointer to objects and `size()` a count: `std::vector<bool>` has no
`data()`, a `std::deque` neither, and a class whose `data()` gives a `void*`
or an iterator hands out no elements. What the pointer points at is the
ELEMENT. An element that is itself such an array and is not trivially
copyable is one more LEVEL (`std::vector<std::vector<T>>`,
`std::vector<std::string>`); the last level's element is the LEAF, and Julia
copies leaves only where the compiler says they are trivially copyable.

`arr_facts<n, version, flags, codes>` states it in its name. `flags`: 1 the
type is an array; 2 one can be built from elements (`ARR_BUILDS`: the last
level by the type's own constructor from a pointer and a count or from two
pointers, a level of arrays as that many default elements each then assigned);
4 it is a view (trivially copyable and destructible, so it owns no elements);
8 its last level is text (a string that owns its characters); 16 the leaf is
trivially copyable; 32 a const one hands out a pointer its elements can be
written through. `codes`: the number of levels, the size of an object of each
level under the first, then the leaf's size, alignment and kind (1 `bool`,
2 and 3 a signed and an unsigned integer, 4 floating point, 5 a pointer, 8 and
9 an enum, 12 a class or union, 13 plain `char`, 15 anything else).
`arr_leaf<n, leaf>` states which type the leaf is.

A constructor is taken at its word only as far as the compiler can check it:
after building, the object is asked how many elements it holds, and one that
does not hold what it was given (two pointers that meant storage and its
capacity) is ended and refused.

The unit includes no header for any of it: a row that names a `std::vector`
has brought its own.
"""
const ARRAY_PREAMBLE = raw"""
// ── A contiguous array: built from elements Julia holds, and read back ──────
// (see OwnershipUnit.ARRAY_PREAMBLE and RepliBuild.CxxArrays; convention 1)
//
// A type is an array by what it has, never by its name: `data()` of a const
// one gives a pointer to objects and `size()` a count. Its element is what
// that pointer points at. An element that is itself such an array and is not
// plain data (a `std::vector` of `std::vector`s, of `std::string`s) is one more
// LEVEL; the last level's element is the LEAF. `arr_facts<n, version, flags,
// codes>` and `arr_leaf<n, leaf>` are instantiated so that their NAMES state
// what the compiler found; the two functions build one from elements and give
// the data and count of an object at any level.
#include <cstddef>

namespace replibuild_force {

template <class...> struct arr_void { typedef void type; };
template <class T> T&& arr_val();

// One level: is T an array, what it holds, and whether a const one hands out
// a pointer the elements can be written through (a view that is not of const).
template <class T, class = void> struct arr_is {
    enum : bool { value = false, writes = false };
    typedef void elem;
};
template <class T> struct arr_is<T, typename arr_void<
        decltype(arr_val<const T&>().data()),
        decltype(static_cast<std::size_t>(arr_val<const T&>().size()))>::type> {
    typedef typename std::remove_cv<decltype(arr_val<const T&>().data())>::type ptr;
    typedef typename std::remove_pointer<ptr>::type pointee;
    typedef typename std::remove_cv<pointee>::type elem;
    enum : bool { value = std::is_pointer<ptr>::value && std::is_object<pointee>::value,
                  writes = std::is_pointer<ptr>::value && std::is_object<pointee>::value && !std::is_const<pointee>::value };
};
// Whether T's element is one more level: an array that is not plain data.
template <class T, bool = arr_is<T>::value> struct arr_nests { enum : bool { value = false }; };
template <class T> struct arr_nests<T, true> {
    enum : bool { value = arr_is<typename arr_is<T>::elem>::value &&
                          !std::is_trivially_copyable<typename arr_is<T>::elem>::value };
};
// A view: nothing to end and its bytes are the object, so it owns no elements.
template <class T> struct arr_view {
    enum : bool { value = std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value };
};
// A level that is text: a string that owns its characters (it has traits and
// an allocator, and holds `char`).
template <class T, class = void> struct arr_text { enum : bool { value = false }; };
template <class T> struct arr_text<T, typename arr_void<typename T::traits_type, typename T::allocator_type>::type> {
    enum : bool { value = std::is_same<typename arr_is<T>::elem, char>::value };
};

// A leaf's kind: 1 bool, 2 signed integer, 3 unsigned integer, 4 floating
// point, 5 pointer, 8 enum (signed), 9 enum (unsigned), 12 class or union,
// 13 plain char, 15 anything else.
template <class E, bool = std::is_enum<E>::value> struct arr_enum_signed { enum : bool { value = false }; };
template <class E> struct arr_enum_signed<E, true> {
    enum : bool { value = std::is_signed<typename std::underlying_type<E>::type>::value };
};
template <class E> struct arr_kind {
    enum : unsigned long long { value =
        std::is_same<E, bool>::value ? 1ull :
        std::is_same<E, char>::value ? 13ull :
        std::is_integral<E>::value ? (std::is_signed<E>::value ? 2ull : 3ull) :
        std::is_floating_point<E>::value ? 4ull :
        std::is_enum<E>::value ? (arr_enum_signed<E>::value ? 8ull : 9ull) :
        std::is_pointer<E>::value ? 5ull :
        (std::is_class<E>::value || std::is_union<E>::value) ? 12ull : 15ull };
};

// What a level's elements are handed over as, and given back as: where they
// are and how many. For a level whose elements are arrays, `p` points at one
// `arr_in` per element.
struct arr_in { const void* p; std::size_t n; };
template <class T> struct arr_guard { T* p; ~arr_guard() { if (p) p->~T(); } };

// Building one level. The last level is built from its plain elements by the
// type's own constructor, from a pointer and a count or from two pointers,
// and is then asked how many it holds: a constructor that meant something
// else by those arguments built another object, which is ended and refused.
// 0: built; 2: not built, and nothing is left.
template <class T, bool Nested = arr_nests<T>::value> struct arr_level {
    typedef typename arr_is<T>::elem E;
    typedef typename arr_is<T>::ptr P;             // `const E*`, or `E*` for a view its elements are written through
    typedef std::integral_constant<int,
        !std::is_trivially_copyable<E>::value ? 0 :
        std::is_constructible<T, P, std::size_t>::value ? 1 :
        std::is_constructible<T, P, P>::value ? 2 : 0> how;
    enum : bool { can = how::value != 0 };
    static int at_(std::integral_constant<int, 1>, void* d, P p, std::size_t n) { ::new (d) T(p, n); return 0; }
    static int at_(std::integral_constant<int, 2>, void* d, P p, std::size_t n) { ::new (d) T(p, p + n); return 0; }
    static int at_(std::integral_constant<int, 0>, void*, P, std::size_t) { return 2; }
    static int at(void* d, const void* p, std::size_t n) {
        if (at_(how(), d, static_cast<P>(const_cast<void*>(p)), n)) return 2;
        T* t = static_cast<T*>(d);
        const T* c = t;
        if (static_cast<std::size_t>(c->size()) != n ||
            (arr_view<T>::value && n && static_cast<const void*>(c->data()) != p)) { t->~T(); return 2; }
        return 0;
    }
};
// A level of arrays: as many default elements as it is to hold, each then
// given the element built by its own level.
template <class T> struct arr_level<T, true> {
    typedef typename arr_is<T>::elem E;
    enum : bool { can = std::is_constructible<T, std::size_t>::value && arr_is<T>::value && !arr_view<T>::value &&
                        std::is_same<decltype(arr_val<T&>().data()), E*>::value &&
                        std::is_move_assignable<E>::value && arr_level<E>::can };
    static int at_(std::true_type, void* d, const void* p, std::size_t n) {
        const arr_in* in = static_cast<const arr_in*>(p);
        T* t = ::new (d) T(n);
        arr_guard<T> whole = { t };
        if (static_cast<std::size_t>(static_cast<const T*>(t)->size()) != n) return 2;
        E* e = t->data();
        for (std::size_t i = 0; i < n; ++i) {
            alignas(E) unsigned char buf[sizeof(E)];
            int rc = arr_level<E>::at(buf, in[i].p, in[i].n);
            if (rc) return rc;
            arr_guard<E> one = { static_cast<E*>(static_cast<void*>(buf)) };
            e[i] = static_cast<E&&>(*one.p);
        }
        whole.p = 0;
        return 0;
    }
    static int at_(std::false_type, void*, const void*, std::size_t) { return 2; }
    static int at(void* d, const void* p, std::size_t n) { return at_(std::integral_constant<bool, can>(), d, p, n); }
};

// The data and count of the object at `o`, which is `level` levels under T.
template <class T, bool Nested = arr_nests<T>::value> struct arr_read {
    static int at(const void* o, std::size_t level, arr_in* out) {
        if (level) return 2;
        const T& t = *static_cast<const T*>(o);
        out->p = t.data();
        out->n = static_cast<std::size_t>(t.size());
        return 0;
    }
};
template <class T> struct arr_read<T, true> {
    static int at(const void* o, std::size_t level, arr_in* out) {
        if (level) return arr_read<typename arr_is<T>::elem>::at(o, level - 1, out);
        const T& t = *static_cast<const T*>(o);
        out->p = t.data();
        out->n = static_cast<std::size_t>(t.size());
        return 0;
    }
};

// The shape as numbers: how many levels; the size of an object of each level
// under the first; then the leaf's size, alignment and kind.
template <unsigned long long...> struct arr_codes {};
template <class T, bool Nested = arr_nests<T>::value, unsigned long long... S> struct arr_desc {
    typedef typename arr_is<T>::elem leaf;
    typedef arr_codes<sizeof...(S) + 1, S..., sizeof(leaf), alignof(leaf), arr_kind<leaf>::value> codes;
    enum : bool { text = arr_text<T>::value, plain = std::is_trivially_copyable<leaf>::value };
};
template <class T, unsigned long long... S> struct arr_desc<T, true, S...>
    : arr_desc<typename arr_is<T>::elem, arr_nests<typename arr_is<T>::elem>::value, S..., sizeof(typename arr_is<T>::elem)> {};

// flags: 1 it is an array; 2 one can be built from elements; 4 it is a view;
// 8 its last level is text; 16 its leaf is plain data; 32 a const one hands
// out a pointer its elements can be written through.
template <class T, bool = arr_is<T>::value> struct arr {           // no array: nothing is built or read
    enum : unsigned long long { flags = 0 };
    typedef arr_codes<> codes;
    typedef void leaf;
    static int make(void*, const void*, std::size_t) { return 2; }
    static int data(const void*, std::size_t, arr_in*) { return 2; }
};
template <class T> struct arr<T, true> {
    enum : unsigned long long { flags =
        1ull | (arr_level<T>::can ? 2ull : 0ull) | (arr_view<T>::value ? 4ull : 0ull) |
        (arr_desc<T>::text ? 8ull : 0ull) | (arr_desc<T>::plain ? 16ull : 0ull) | (arr_is<T>::writes ? 32ull : 0ull) };
    typedef typename arr_desc<T>::codes codes;
    typedef typename arr_desc<T>::leaf leaf;
    static int make(void* d, const void* p, std::size_t n) { return arr_level<T>::at(d, p, n); }
    static int data(const void* o, std::size_t level, arr_in* out) { return arr_read<T>::at(o, level, out); }
};
// The type a row's line named, with a reference cut.
template <class T> struct arr_of { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };

template <unsigned long long N, unsigned long long Version, unsigned long long Flags, class Codes> void arr_facts() {}
template <unsigned long long N, class Leaf> void arr_leaf() {}

}  // namespace replibuild_force

#define RB_OWN_ARR(...) replibuild_force::arr<replibuild_force::arr_of<__VA_ARGS__>::type>
#define RB_OWN_ARRAY_ROW(n, ...) \
    RB_OWN_ROW(n, replibuild_force::arr_of<__VA_ARGS__>::type) \
    template void replibuild_force::arr_facts<n, 1, RB_OWN_ARR(__VA_ARGS__)::flags, RB_OWN_ARR(__VA_ARGS__)::codes>(); \
    template void replibuild_force::arr_leaf<n, RB_OWN_ARR(__VA_ARGS__)::leaf>(); \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_arrmake_##n(void* d, const void* p, std::size_t len) { \
        RB_OWN_TRY { return RB_OWN_ARR(__VA_ARGS__)::make(d, p, len); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_arrdata_##n(const void* o, std::size_t level, replibuild_force::arr_in* out) { \
        return RB_OWN_ARR(__VA_ARGS__)::data(o, level, out); } }
"""

"""
The C++ a unit with a row that states what a FIXED array is (`states_fixed`:
a `fixed` row, nominated by `FunctionGen.fixed_array_key`, or an `array` row
whose elements may be one) adds after the other blocks, and only such a unit,
so that every other unit's text is what it was. It compiles no function: a
fixed array's bytes are its elements, and nothing about one is built, read or
ended by anything but its bytes.

A type is a fixed array by what it has, never by its name: a class that is
trivially copyable, a const one hands out its elements (`data()` gives a
pointer to objects, or else `[0]` a reference to one), a value of it the
compiler makes at compile time has its first element at its own address and
says how many it holds (`size()`), and its size and alignment are exactly that
many elements' (`fixed_is`). So `std::span<T, N>` (its elements are elsewhere),
`std::vector` (not trivially copyable), a class with one more member than it
counts, a zero-length array, and a class the compiler cannot make or ask at
compile time are not. Asked of `data()` where a value made at compile time
answers it (C++17's `std::array`), else of `[0]` (C++14's); a unit compiled as
C++11 can ask neither, and states no fixed array. What a question's body needs
of the type stands in its declaration too (`fixed_count`'s `size()`): an error
in a body is no substitution failure, and refused the array around a class that
only has `[0]` (a `glm::vec`), where the class is simply no array itself.

`fixed_facts<n, version, fixed_codes<levels, N..., size, align, kind>>` states
it in its name: how many levels of fixed arrays (`std::array<std::array<double,
3>, 3>` is two; a type that is no fixed array has none), the count of each,
then the last level's element (the LEAF): its size, alignment and kind (the
kinds `ARRAY_PREAMBLE` numbers). `fixed_leaf<n, leaf>` states which type the
leaf is. A `fixed` row states them of its own type (`RB_OWN_FIXED_ROW`), beside
the three functions every row has; an `array` row with `leaf_fixed` states
them of its leaf (`RB_OWN_ARRAY_FIXED_ROW`), beside its own five.
"""
const FIXED_PREAMBLE = raw"""
// ── A fixed array: N elements of one type, in the object itself ────────────
// (see OwnershipUnit.FIXED_PREAMBLE; convention 1)
//
// A type is a fixed array by what it has, never by its name: it is a class
// that is trivially copyable, a const one hands out its elements (`data()`, or
// else `[0]`), a value of it made at compile time has them at its own address
// and says how many (`size()`), and its bytes are exactly that many elements
// and nothing else. `fixed_facts<n, version, codes>` and `fixed_leaf<n, leaf>`
// are instantiated so that their NAMES state what the compiler found.
#include <cstddef>

namespace replibuild_force {

template <class...> struct fixed_void { typedef void type; };
template <class T> T&& fixed_val();

// What a const T hands out: a pointer from `data()`, or a reference from `[0]`.
template <class T, class = void> struct fixed_by_data { enum : bool { has = false }; typedef void elem; };
template <class T> struct fixed_by_data<T, typename fixed_void<decltype(fixed_val<const T&>().data())>::type> {
    typedef typename std::remove_cv<decltype(fixed_val<const T&>().data())>::type ptr;
    enum : bool { has = std::is_pointer<ptr>::value && std::is_object<typename std::remove_pointer<ptr>::type>::value };
    typedef typename std::remove_cv<typename std::remove_pointer<ptr>::type>::type elem;
};
template <class T, class = void> struct fixed_by_index { enum : bool { has = false }; typedef void elem; };
template <class T> struct fixed_by_index<T, typename fixed_void<decltype(fixed_val<const T&>()[0])>::type> {
    typedef decltype(fixed_val<const T&>()[0]) ref;
    enum : bool { has = std::is_lvalue_reference<ref>::value && std::is_object<typename std::remove_reference<ref>::type>::value };
    typedef typename std::remove_cv<typename std::remove_reference<ref>::type>::type elem;
};

// Asked of a value the compiler makes itself: where its first element is, and
// how many it says it holds. A type that cannot be made, or asked, at compile
// time says nothing (a substitution failure), and is no fixed array.
template <class T> constexpr decltype(static_cast<void>(T{}), true) fixed_first_by_data() {
    T t{};
    return static_cast<const void*>(static_cast<const T&>(t).data()) == static_cast<const void*>(&t);
}
template <class T> constexpr decltype(static_cast<void>(T{}), true) fixed_first_by_index() {
    T t{};
    return static_cast<const void*>(&static_cast<const T&>(t)[0]) == static_cast<const void*>(&t);
}
template <class T> constexpr decltype(static_cast<std::size_t>(T{}.size())) fixed_count() { return static_cast<std::size_t>(T{}.size()); }

template <class T, bool Ask, class = void> struct fixed_first_data { enum : bool { value = false }; };
template <class T> struct fixed_first_data<T, true, typename fixed_void<char[fixed_first_by_data<T>() ? 1 : 2]>::type> {
    enum : bool { value = fixed_first_by_data<T>() };
};
template <class T, bool Ask, class = void> struct fixed_first_index { enum : bool { value = false }; };
template <class T> struct fixed_first_index<T, true, typename fixed_void<char[fixed_first_by_index<T>() ? 1 : 2]>::type> {
    enum : bool { value = fixed_first_by_index<T>() };
};
template <class T, bool Ask, class = void> struct fixed_size { enum : bool { known = false }; enum : std::size_t { value = 0 }; };
template <class T> struct fixed_size<T, true, typename fixed_void<char[fixed_count<T>() + 1]>::type> {
    enum : bool { known = true };
    enum : std::size_t { value = fixed_count<T>() };
};
// Whether `count` elements of E are T's bytes and nothing else (no E: no).
template <class T, class E, std::size_t N, bool = std::is_object<E>::value && N >= 1> struct fixed_fills {
    enum : bool { value = false };
};
template <class T, class E, std::size_t N> struct fixed_fills<T, E, N, true> {
    enum : bool { value = sizeof(T) == N * sizeof(E) && alignof(T) == alignof(E) };
};

template <class T, bool = std::is_class<T>::value && std::is_trivially_copyable<T>::value &&
                          std::is_default_constructible<T>::value>
struct fixed_is {
    enum : bool { value = false };
    enum : std::size_t { count = 0 };
    typedef void elem;
};
template <class T> struct fixed_is<T, true> {
    // By `data()` where a value made at compile time answers it (C++17's
    // std::array), else by `[0]` (C++14's).
    enum : bool { by_data = fixed_first_data<T, fixed_by_data<T>::has>::value,
                  by_index = !by_data && fixed_first_index<T, fixed_by_index<T>::has>::value };
    typedef typename std::conditional<by_data, typename fixed_by_data<T>::elem, typename fixed_by_index<T>::elem>::type elem;
    enum : std::size_t { count = fixed_size<T, by_data || by_index>::value };
    enum : bool { value = (by_data || by_index) && fixed_size<T, by_data || by_index>::known &&
                          fixed_fills<T, elem, count>::value };
};

// An element's kind: 1 bool, 2 signed integer, 3 unsigned integer, 4 floating
// point, 5 pointer, 8 enum (signed), 9 enum (unsigned), 12 class or union,
// 13 plain char, 15 anything else.
template <class E, bool = std::is_enum<E>::value> struct fixed_enum_signed { enum : bool { value = false }; };
template <class E> struct fixed_enum_signed<E, true> {
    enum : bool { value = std::is_signed<typename std::underlying_type<E>::type>::value };
};
template <class E> struct fixed_kind {
    enum : unsigned long long { value =
        std::is_same<E, bool>::value ? 1ull :
        std::is_same<E, char>::value ? 13ull :
        std::is_integral<E>::value ? (std::is_signed<E>::value ? 2ull : 3ull) :
        std::is_floating_point<E>::value ? 4ull :
        std::is_enum<E>::value ? (fixed_enum_signed<E>::value ? 8ull : 9ull) :
        std::is_pointer<E>::value ? 5ull :
        (std::is_class<E>::value || std::is_union<E>::value) ? 12ull : 15ull };
};

// The shape as numbers: how many levels of fixed arrays, the count of each,
// then the last level's element (the LEAF): its size, alignment and kind. A
// type that is no fixed array has no level.
template <unsigned long long...> struct fixed_codes {};
template <class T, bool = fixed_is<T>::value, unsigned long long... Ns> struct fixed_desc {
    typedef fixed_codes<sizeof...(Ns), Ns..., sizeof(T), alignof(T), fixed_kind<T>::value> codes;
    typedef T leaf;
};
template <class T, unsigned long long... Ns> struct fixed_desc<T, true, Ns...>
    : fixed_desc<typename fixed_is<T>::elem, fixed_is<typename fixed_is<T>::elem>::value, Ns..., fixed_is<T>::count> {};
template <bool B> struct fixed_desc<void, B> { typedef fixed_codes<0> codes; typedef void leaf; };

// The type a row's line named, with a reference and cv cut.
template <class T> struct fixed_of { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };

template <unsigned long long N, unsigned long long Version, class Codes> void fixed_facts() {}
template <unsigned long long N, class Leaf> void fixed_leaf() {}

}  // namespace replibuild_force

#define RB_OWN_FIXED_FACTS(n, ...) \
    template void replibuild_force::fixed_facts<n, 1, replibuild_force::fixed_desc<__VA_ARGS__>::codes>(); \
    template void replibuild_force::fixed_leaf<n, replibuild_force::fixed_desc<__VA_ARGS__>::leaf>();
#define RB_OWN_FIXED_ROW(n, ...) \
    RB_OWN_ROW(n, replibuild_force::fixed_of<__VA_ARGS__>::type) \
    RB_OWN_FIXED_FACTS(n, replibuild_force::fixed_of<__VA_ARGS__>::type)
#define RB_OWN_ARRAY_FIXED_ROW(n, ...) \
    RB_OWN_ARRAY_ROW(n, __VA_ARGS__) \
    RB_OWN_FIXED_FACTS(n, RB_OWN_ARR(__VA_ARGS__)::leaf)
"""

"""
The C++ a unit with a `list` row (`FunctionGen.list_key`) adds after the
preamble, and only such a unit: the question whether a type is a list of
initial values and of what, the function that makes one over elements the
caller holds, and the row that compiles it beside the other three. Written
apart, like `STRING_PREAMBLE`, so that every other unit's text is what it was.

A list of initial values is known by what it has, never by its name: `begin()`
of a const one gives a pointer to const objects and `size()` a count, it is made
from nothing, it is trivially copyable and destructible (it owns no elements),
and it is exactly two words. `std::initializer_list` offers no constructor from
elements, and which word is which is its standard library's business. So the
function writes a pointer and a count, ASKS THE OBJECT, and believes it only
where `begin()` is that pointer and `size()` that count; else it writes them
the other way round and asks again; else it answers 2, and nothing was made. No
one outside this function knows the order.

`list_facts<n, version, flags, size, align, kind>` states it in its name.
`flags`: 1 the type is such a list; of its element, 2 it is trivially copyable,
4 it can be copied, 8 it has a destructor to run, 16 it is text (a string that
owns its characters), 32 it is such a list itself. Then the element's size,
alignment and kind (the kinds `ARRAY_PREAMBLE` numbers). `list_elem<n, E>`
states which type the element is. The unit includes no header for any of it: a
row that names a `std::initializer_list` has brought its own.
"""
const LIST_PREAMBLE = raw"""
// ── A list of initial values, made over elements Julia holds ───────────────
// (see OwnershipUnit.LIST_PREAMBLE and RepliBuild.CxxArrays; convention 1)
//
// A type is one by what it has, never by its name: `begin()` of a const one
// gives a pointer to const objects, `size()` a count, and it is two words that
// own nothing. It has no constructor from elements, so its words are written
// and the object is asked what it holds: which word is which is never assumed.
// `list_facts<n, version, flags, size, align, kind>` and `list_elem<n, E>` are
// instantiated so that their NAMES state what the compiler found.
#include <cstddef>

namespace replibuild_force {

template <class...> struct list_void { typedef void type; };
template <class T> T&& list_val();

struct list_pointer_first { const void* p; std::size_t n; };
struct list_count_first { std::size_t n; const void* p; };

template <class T, class = void> struct list_is { enum : bool { value = false }; typedef void elem; };
template <class T> struct list_is<T, typename list_void<
        decltype(list_val<const T&>().begin()),
        decltype(static_cast<std::size_t>(list_val<const T&>().size()))>::type> {
    typedef typename std::remove_cv<decltype(list_val<const T&>().begin())>::type ptr;
    typedef typename std::remove_pointer<ptr>::type pointee;
    typedef typename std::remove_cv<pointee>::type elem;
    enum : bool { value = std::is_pointer<ptr>::value && std::is_object<pointee>::value && std::is_const<pointee>::value &&
                          std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value &&
                          std::is_default_constructible<T>::value &&
                          sizeof(T) == sizeof(list_pointer_first) && alignof(T) == alignof(list_pointer_first) };
};

// An element that is text: a string that owns its characters (it has traits
// and an allocator, and `data()` gives its `char`s).
template <class E, class = void> struct list_text { enum : bool { value = false }; };
template <class E> struct list_text<E, typename list_void<typename E::traits_type, typename E::allocator_type,
        decltype(list_val<const E&>().data())>::type> {
    enum : bool { value = std::is_same<decltype(list_val<const E&>().data()), const char*>::value };
};

// An element's kind: 1 bool, 2 signed integer, 3 unsigned integer, 4 floating
// point, 5 pointer, 8 enum (signed), 9 enum (unsigned), 12 class or union,
// 13 plain char, 15 anything else.
template <class E, bool = std::is_enum<E>::value> struct list_enum_signed { enum : bool { value = false }; };
template <class E> struct list_enum_signed<E, true> {
    enum : bool { value = std::is_signed<typename std::underlying_type<E>::type>::value };
};
template <class E> struct list_kind {
    enum : unsigned long long { value =
        std::is_same<E, bool>::value ? 1ull :
        std::is_same<E, char>::value ? 13ull :
        std::is_integral<E>::value ? (std::is_signed<E>::value ? 2ull : 3ull) :
        std::is_floating_point<E>::value ? 4ull :
        std::is_enum<E>::value ? (list_enum_signed<E>::value ? 8ull : 9ull) :
        std::is_pointer<E>::value ? 5ull :
        (std::is_class<E>::value || std::is_union<E>::value) ? 12ull : 15ull };
};

template <class T, bool = list_is<T>::value> struct own_list {     // no such list: nothing is made
    typedef void elem;
    enum : unsigned long long { flags = 0, size = 0, align = 0, kind = 0 };
    static int from(void*, const void*, std::size_t) { return 2; }
};
template <class T> struct own_list<T, true> {
    typedef typename list_is<T>::elem elem;
    enum : unsigned long long {
        flags = 1ull | (std::is_trivially_copyable<elem>::value ? 2ull : 0ull) |
                (std::is_copy_constructible<elem>::value ? 4ull : 0ull) |
                (std::is_trivially_destructible<elem>::value ? 0ull : 8ull) |
                (list_text<elem>::value ? 16ull : 0ull) | (list_is<elem>::value ? 32ull : 0ull),
        size = sizeof(elem), align = alignof(elem), kind = list_kind<elem>::value
    };
    // One order of the two words: written, and then asked of the object.
    template <class Words> static bool holds(void* d, const void* p, std::size_t n) {
        Words w;
        w.p = p;
        w.n = n;
        T t;
        __builtin_memcpy(static_cast<void*>(&t), &w, sizeof(T));
        const T& c = t;
        if (static_cast<const void*>(c.begin()) != p || static_cast<std::size_t>(c.size()) != n) return false;
        __builtin_memcpy(d, static_cast<const void*>(&t), sizeof(T));
        return true;
    }
    static int from(void* d, const void* p, std::size_t n) {
        return holds<list_pointer_first>(d, p, n) || holds<list_count_first>(d, p, n) ? 0 : 2;
    }
};
// The type a row's line named, with a reference and cv cut.
template <class T> struct list_of { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };

template <unsigned long long N, unsigned long long Version, unsigned long long Flags, unsigned long long Size,
          unsigned long long Align, unsigned long long Kind> void list_facts() {}
template <unsigned long long N, class E> void list_elem() {}

}  // namespace replibuild_force

#define RB_OWN_LIST(...) replibuild_force::own_list<replibuild_force::list_of<__VA_ARGS__>::type>
#define RB_OWN_LIST_ROW(n, ...) \
    RB_OWN_ROW(n, replibuild_force::list_of<__VA_ARGS__>::type) \
    template void replibuild_force::list_facts<n, 1, RB_OWN_LIST(__VA_ARGS__)::flags, RB_OWN_LIST(__VA_ARGS__)::size, \
                                               RB_OWN_LIST(__VA_ARGS__)::align, RB_OWN_LIST(__VA_ARGS__)::kind>(); \
    template void replibuild_force::list_elem<n, RB_OWN_LIST(__VA_ARGS__)::elem>(); \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_listmake_##n(void* d, const void* p, std::size_t len) { \
        RB_OWN_TRY { return RB_OWN_LIST(__VA_ARGS__)::from(d, p, len); } RB_OWN_CATCH } }
"""

"""
The C++ a unit with a `function` row (`FunctionGen.std_function_key`) adds
after the preamble, and only such a unit: what makes a `std::function` from a
Julia function, what calls one, and the row that compiles both beside the
other three. Written apart, like `STRING_PREAMBLE`, so that every other unit's
text is what it was.

`fn<T>` is specialized for `std::function<R(A...)>` alone, so the compiler
says whether a row named one (`is`), and what its call takes and returns
(`codes`: per position a kind and a size, then what a pointer or reference
leads to). `RepliBuild.CxxFunctions` reads the numbers; nothing reads the
type's spelling or its layout, which libstdc++ and libc++ do not share.

Text is one of the kinds (14): a string that owns its characters, by value,
by const reference or by rvalue reference, and one returned by value. C++
lends its characters for the length of a call (`fn_str`) and takes characters
through a function that copies them (`fn_sink`), in both directions, so no
string's layout is read here either. The unit includes no header for a string:
one is known by what it has (`fn_owns_text`), and a row that names one has
brought its own header.
"""
const FN_PREAMBLE = raw"""
// ── std::function: one made from a Julia function, one called from Julia ────
// (see OwnershipUnit.FN_PREAMBLE and RepliBuild.CxxFunctions; convention 2)
//
// A made function holds `fn_julia`, a callable whose copies share one
// context (the library may copy a std::function freely). The context is
// three words the wrapper's runtime allocated and frees: the Julia object the
// call is made with, how many copies are alive, and a count that goes up once
// when the last of them is destroyed. Nothing here runs Julia code to say so:
// a destructor may run on a thread Julia did not start, or after Julia has
// shut down. The counts are kept with the compiler's own atomic operations,
// so the unit includes no header for them and adds no standard type to the
// library's debug information.
//
// The call goes to a C function `R (*)(void* holder, unsigned long long*
// thrown, A...)`. When it sets `*thrown`, the Julia function threw and the
// error is kept on the Julia side under that number: `fn_julia` throws
// `julia_error`, whose text carries it, and the wrapped call that catches it
// gives the Julia error back. A unit compiled without exceptions
// cannot throw (`fn_flags`), and its made functions are never asked to.
#include <cstddef>
#include <exception>
#include <functional>

namespace replibuild_force {

struct fn_ctx {
    void* holder;
    std::size_t copies;
    std::size_t released;
};

// The text Julia finds the number in (`CxxFunctions.thrown_id`), written
// without <cstdio>.
inline void fn_text(char* out, std::size_t len, const char* a, unsigned long long id, const char* b) {
    std::size_t k = 0;
    for (; *a && k + 1 < len; ++a) out[k++] = *a;
    char digits[24];
    int n = 0;
    do { digits[n++] = (char)('0' + id % 10); id /= 10; } while (id);
    while (n && k + 1 < len) out[k++] = digits[--n];
    for (; *b && k + 1 < len; ++b) out[k++] = *b;
    out[k] = 0;
}
inline void fn_copy_text(char* out, std::size_t len, const char* a) {
    std::size_t k = 0;
    if (!len) return;
    for (; a && *a && k + 1 < len; ++a) out[k++] = *a;
    out[k] = 0;
}
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
// A type of the unit's own, so that no standard header beyond <exception> is
// included for it; caught as a `std::exception`, and found by its text.
struct julia_error : std::exception {
    char text[96];
    explicit julia_error(unsigned long long id) {
        fn_text(text, sizeof text, "RepliBuild: Julia error #", id, ", thrown by a Julia function C++ called");
    }
    const char* what() const noexcept override { return text; }
};
[[noreturn]] inline void fn_raise(unsigned long long id) { throw julia_error(id); }
enum : unsigned long long { fn_flags = 1ull };
#  define RB_FN_TRY try
#  define RB_FN_CATCH(buf, len) \
    catch (const std::exception& e) { replibuild_force::fn_copy_text(buf, len, e.what()); return 1; } \
    catch (...) { replibuild_force::fn_copy_text(buf, len, "unknown C++ exception"); return 1; }
#  define RB_FN_CATCH_ALL catch (...) { return 1; }
#else
[[noreturn]] inline void fn_raise(unsigned long long) { std::terminate(); }
enum : unsigned long long { fn_flags = 0ull };
#  define RB_FN_TRY
#  define RB_FN_CATCH(buf, len)
#  define RB_FN_CATCH_ALL
#endif

// What the C call takes for a C++ `T` that is not text: a reference to a
// const scalar is its value; anything else is itself, and a reference crosses
// as an address.
template <class T> struct fn_scalar {
    typedef typename std::remove_cv<T>::type U;
    enum : bool { value = std::is_arithmetic<U>::value || std::is_enum<U>::value || std::is_pointer<U>::value };
};
template <class T> struct fn_by_value {
    typedef typename std::remove_reference<T>::type V;
    enum : bool { value = std::is_lvalue_reference<T>::value && std::is_const<V>::value && fn_scalar<V>::value };
};
template <class T, bool = fn_by_value<T>::value> struct fn_plain { typedef T type; };
template <class T> struct fn_plain<T, true> { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };

// Text. A string that owns its characters is known by what it has, never by
// a header of this unit's: a row that names one has brought its own. That is
// `std::string`, with any allocator; not a view (it has no allocator, and
// what it points at would be gone), not a container of `char` (no traits).
// Such a string by value, by const reference or by rvalue reference crosses
// as its characters: C++ lends them for the length of the call (`fn_str`),
// and takes them through a function that copies (`fn_sink`). One the callee
// writes (`std::string&`) is an address, like any reference.
struct fn_str { const char* p; std::size_t n; };
struct fn_sink { void* to; int (*put)(void* to, const char* p, std::size_t n); };
template <class T> T&& fn_val();
template <class...> struct fn_void { typedef void type; };
// Built from characters and a count: asked only of a string whose allocator
// can be made from nothing, since the constructor's default argument makes one.
template <class T, bool = std::is_default_constructible<typename T::allocator_type>::value> struct fn_from_chars {
    enum : bool { value = false };
};
template <class T> struct fn_from_chars<T, true> {
    enum : bool { value = std::is_default_constructible<T>::value && std::is_constructible<T, const char*, std::size_t>::value };
};
template <class T, class = void> struct fn_owns_text { enum : bool { value = false }; };
template <class T> struct fn_owns_text<T, typename fn_void<
        typename T::traits_type, typename T::allocator_type,
        decltype(static_cast<const char*>(fn_val<const T&>().data())),
        decltype(static_cast<std::size_t>(fn_val<const T&>().size()))>::type> {
    enum : bool { value = std::is_same<typename T::value_type, char>::value && fn_from_chars<T>::value };
};
template <class T> struct fn_text_arg {   // an argument that is text
    typedef typename std::remove_reference<T>::type V;
    enum : bool { value = fn_owns_text<typename std::remove_cv<V>::type>::value &&
                          !(std::is_lvalue_reference<T>::value && !std::is_const<V>::value) };
};
template <class R> struct fn_text_ret {   // a result that is text: by value only
    enum : bool { value = !std::is_reference<R>::value && fn_owns_text<typename std::remove_cv<R>::type>::value };
};
// What the C call takes for an argument, and gives back for a result: text is
// lent as a pointer to `fn_str`, and returned by nothing, through a sink.
template <class T, bool = fn_text_arg<T>::value> struct fn_pass { typedef typename fn_plain<T>::type type; };
template <class T> struct fn_pass<T, true> { typedef const fn_str* type; };
template <class R, bool = fn_text_ret<R>::value> struct fn_back { typedef typename fn_plain<R>::type type; };
template <class R> struct fn_back<R, true> { typedef void type; };

template <class T, bool = std::is_enum<T>::value> struct fn_enum_signed { enum : bool { value = false }; };
template <class T> struct fn_enum_signed<T, true> { enum : bool { value = std::is_signed<typename std::underlying_type<T>::type>::value }; };
template <class T, bool = fn_scalar<T>::value> struct fn_size { enum : unsigned long long { value = 0 }; };
template <class T> struct fn_size<T, true> { enum : unsigned long long { value = sizeof(T) }; };

// kind * 256 + size. Kinds: 0 void, 1 bool, 2 signed integer, 3 unsigned
// integer, 4 floating point, 5 pointer, 6 pointer to const, 7 rvalue
// reference, 8 enum (signed), 9 enum (unsigned), 10 reference, 11 reference
// to const, 12 class or union by value, 13 plain char, 14 text (`fn_text_arg`,
// `fn_text_ret`: its size is a pointer's), 15 anything else.
template <class T> struct fn_code {
    typedef typename std::remove_cv<T>::type U;
    enum : unsigned long long { value =
        (std::is_void<U>::value ? 0ull :
         std::is_same<U, bool>::value ? 1ull :
         std::is_same<U, char>::value ? 13ull :
         std::is_integral<U>::value ? (std::is_signed<U>::value ? 2ull : 3ull) :
         std::is_floating_point<U>::value ? 4ull :
         std::is_enum<U>::value ? (fn_enum_signed<U>::value ? 8ull : 9ull) :
         std::is_pointer<U>::value ? (std::is_const<typename std::remove_pointer<U>::type>::value ? 6ull : 5ull) :
         std::is_lvalue_reference<T>::value ? (std::is_const<typename std::remove_reference<T>::type>::value ? 11ull : 10ull) :
         std::is_rvalue_reference<T>::value ? 7ull :
         (std::is_class<U>::value || std::is_union<U>::value) ? 12ull : 15ull) * 256ull +
        (std::is_reference<T>::value ? sizeof(void*) : (unsigned long long)fn_size<U>::value) };
};
// What a pointer or a reference leads to; 0 for anything else.
template <class T> struct fn_target {
    typedef typename std::remove_cv<T>::type U;
    typedef typename std::remove_pointer<typename std::remove_reference<U>::type>::type P;
    enum : unsigned long long { value =
        (std::is_pointer<U>::value || std::is_reference<T>::value) ? (unsigned long long)fn_code<P>::value : 0ull };
};

// A position's two numbers: text is its own kind, anything else is what the
// C call takes for it.
enum : unsigned long long { fn_text_code = 14ull * 256ull + sizeof(void*) };
template <class A> struct fn_arg_code {
    enum : unsigned long long {
        value = fn_text_arg<A>::value ? (unsigned long long)fn_text_code : (unsigned long long)fn_code<typename fn_plain<A>::type>::value,
        target = fn_text_arg<A>::value ? 0ull : (unsigned long long)fn_target<typename fn_plain<A>::type>::value };
};
template <class R> struct fn_ret_code {
    enum : unsigned long long {
        value = fn_text_ret<R>::value ? (unsigned long long)fn_text_code : (unsigned long long)fn_code<typename fn_plain<R>::type>::value,
        target = fn_text_ret<R>::value ? 0ull : (unsigned long long)fn_target<typename fn_plain<R>::type>::value };
};

template <unsigned long long...> struct fn_codes {};
template <unsigned long long N, unsigned long long Version, unsigned long long Flags, class Codes> void fn_facts() {}
// The type a row named, in the name of an instantiation: two rows whose lines
// spell one type two ways state the same type here (`OwnershipUnit.merged`).
template <unsigned long long N, class T> void fn_type() {}

// An argument as it is handed to the C call: itself, or for text a pointer to
// its characters and their count, good until the call returns.
struct fn_lent {
    fn_str s;
    operator const fn_str*() const { return &s; }
};
template <class A, bool = fn_text_arg<A>::value> struct fn_lend {
    static A&& of(typename std::remove_reference<A>::type& a) { return static_cast<A&&>(a); }
};
template <class A> struct fn_lend<A, true> {
    static fn_lent of(const typename std::remove_reference<A>::type& a) { fn_lent v = { { a.data(), a.size() } }; return v; }
};
// What a sink's `put` is for a string C++ holds: the characters, copied in.
// 1 when the copy threw (no memory), and the string is as it was.
template <class S> struct fn_put {
    static int into(void* to, const char* p, std::size_t n) {
        RB_FN_TRY { *static_cast<S*>(to) = S(p, n); return 0; } RB_FN_CATCH_ALL
    }
};
// The C function: `CR (*)(holder, thrown, arguments...)`, and for a text
// result `void (*)(holder, thrown, sink, arguments...)`.
template <bool Sink, class CR, class... P> struct fn_entry { typedef CR (*type)(void*, unsigned long long*, P...); };
template <class CR, class... P> struct fn_entry<true, CR, P...> { typedef void (*type)(void*, unsigned long long*, const fn_sink*, P...); };

template <class R, class... A> struct fn_julia {
    typedef typename fn_back<R>::type CR;
    typedef typename fn_entry<fn_text_ret<R>::value, CR, typename fn_pass<A>::type...>::type entry;
    // 0: a value comes back; 1: nothing does; 2: text does, through a sink.
    typedef std::integral_constant<int, fn_text_ret<R>::value ? 2 : std::is_void<R>::value ? 1 : 0> how;
    fn_ctx* ctx;
    entry call;
    fn_julia(fn_ctx* c, entry e) : ctx(c), call(e) { __atomic_add_fetch(&ctx->copies, 1, __ATOMIC_SEQ_CST); }
    fn_julia(const fn_julia& o) : ctx(o.ctx), call(o.call) { __atomic_add_fetch(&ctx->copies, 1, __ATOMIC_SEQ_CST); }
    ~fn_julia() {
        if (__atomic_sub_fetch(&ctx->copies, 1, __ATOMIC_SEQ_CST) == 0)
            __atomic_add_fetch(&ctx->released, 1, __ATOMIC_SEQ_CST);
    }
    CR run(std::integral_constant<int, 1>, A... a) const {
        unsigned long long thrown = 0;
        call(ctx->holder, &thrown, fn_lend<A>::of(a)...);
        if (thrown) fn_raise(thrown);
    }
    CR run(std::integral_constant<int, 0>, A... a) const {
        unsigned long long thrown = 0;
        CR r = call(ctx->holder, &thrown, fn_lend<A>::of(a)...);
        if (thrown) fn_raise(thrown);
        return static_cast<CR&&>(r);
    }
    typename std::remove_cv<R>::type run(std::integral_constant<int, 2>, A... a) const {
        typename std::remove_cv<R>::type r;
        fn_sink k = { &r, &fn_put<typename std::remove_cv<R>::type>::into };
        unsigned long long thrown = 0;
        call(ctx->holder, &thrown, &k, fn_lend<A>::of(a)...);
        if (thrown) fn_raise(thrown);
        return r;
    }
    R operator()(A... a) const { return run(how(), static_cast<A&&>(a)...); }
};

template <std::size_t...> struct fn_seq {};
template <std::size_t N, std::size_t... I> struct fn_make_seq : fn_make_seq<N - 1, N - 1, I...> {};
template <std::size_t... I> struct fn_make_seq<0, I...> { typedef fn_seq<I...> type; };

// One argument read from the storage Julia put it in: the value; for what
// crosses as an address the address stored there; for text a `fn_str`, which
// a string is built from. And the result written where Julia reads it: the
// value, the address, or for text its characters given to the `fn_sink`
// stored there.
template <class A, int = fn_text_arg<A>::value ? 2 : std::is_reference<typename fn_plain<A>::type>::value ? 1 : 0> struct fn_read {
    static A&& at(void* p) { return static_cast<A&&>(*static_cast<typename std::remove_reference<A>::type*>(p)); }
};
template <class A> struct fn_read<A, 1> {
    static A&& at(void* p) { return static_cast<A&&>(**static_cast<typename std::remove_reference<A>::type**>(p)); }
};
template <class A> struct fn_read<A, 2> {
    typedef typename std::remove_cv<typename std::remove_reference<A>::type>::type S;
    static S at(void* p) { const fn_str* v = static_cast<const fn_str*>(p); return S(v->p, v->n); }
};
template <class R, int = fn_text_ret<R>::value ? 2 : std::is_reference<typename fn_plain<R>::type>::value ? 1 : 0> struct fn_store {
    template <class V> static void to(void* ret, V&& v) {
        ::new (ret) typename std::remove_cv<typename fn_plain<R>::type>::type(static_cast<V&&>(v));
    }
};
template <class R> struct fn_store<R, 1> {
    template <class V> static void to(void* ret, V&& v) { *static_cast<const void**>(ret) = &v; }
};
template <class R> struct fn_store<R, 2> {
    template <class V> static void to(void* ret, V&& v) {
        const fn_sink* k = static_cast<const fn_sink*>(ret);
        k->put(k->to, v.data(), v.size());
    }
};

template <class T> struct fn {            // not a std::function: nothing is made or called
    enum : unsigned long long { is = 0 };
    typedef fn_codes<> codes;
    static int make(void*, void*, void*) { return 2; }
    static int invoke(const void*, void*, void**, char*, std::size_t) { return 3; }
};
template <class R, class... A> struct fn<std::function<R(A...)>> {
    enum : unsigned long long { is = 2 };
    typedef std::function<R(A...)> F;
    typedef fn_codes<fn_ret_code<R>::value, fn_ret_code<R>::target,
                     fn_arg_code<A>::value..., fn_arg_code<A>::target...> codes;
    // 0: built at `dst`, and `ctx` is released when its last copy is
    // destroyed; 1: building it threw, nothing was built, and `ctx` is
    // released already (the one copy made here is gone).
    static int make(void* dst, void* call, void* ctx) {
        RB_FN_TRY {
            fn_julia<R, A...> j(static_cast<fn_ctx*>(ctx), reinterpret_cast<typename fn_julia<R, A...>::entry>(call));
            ::new (dst) F(j);
            return 0;
        } RB_FN_CATCH_ALL
    }
    template <std::size_t... I> static void call_(std::true_type, const F& f, void*, void** args, fn_seq<I...>) {
        (void)args;
        f(fn_read<A>::at(args[I])...);
    }
    template <std::size_t... I> static void call_(std::false_type, const F& f, void* ret, void** args, fn_seq<I...>) {
        (void)args;
        fn_store<R>::to(ret, f(fn_read<A>::at(args[I])...));
    }
    // 0: called, and the result is at `ret`; 1: it threw, and the message is
    // in `err`; 2: it is empty (C++ would throw std::bad_function_call).
    static int invoke(const void* p, void* ret, void** args, char* err, std::size_t len) {
        const F& f = *static_cast<const F*>(p);
        if (!f) return 2;
        RB_FN_TRY {
            call_(std::is_void<R>(), f, ret, args, typename fn_make_seq<sizeof...(A)>::type());
            return 0;
        } RB_FN_CATCH(err, len)
    }
};

// The type a row's line named, with a reference or one pointer cut.
template <class T> struct fn_of {
    typedef typename std::remove_cv<typename std::remove_pointer<typename std::remove_cv<
        typename std::remove_reference<T>::type>::type>::type>::type type;
};

}  // namespace replibuild_force

#define RB_OWN_FN_ROW(n, ...) \
    RB_OWN_ROW(n, replibuild_force::fn_of<__VA_ARGS__>::type) \
    template void replibuild_force::fn_facts<n, 2, (unsigned long long)replibuild_force::fn_flags + (unsigned long long)replibuild_force::fn<replibuild_force::fn_of<__VA_ARGS__>::type>::is, \
                                             replibuild_force::fn<replibuild_force::fn_of<__VA_ARGS__>::type>::codes>(); \
    template void replibuild_force::fn_type<n, replibuild_force::fn_of<__VA_ARGS__>::type>(); \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_fnmake_##n(void* d, void* call, void* ctx) { \
        return replibuild_force::fn<replibuild_force::fn_of<__VA_ARGS__>::type>::make(d, call, ctx); } \
    RB_OWN_EXPORT int replibuild_own_fncall_##n(const void* f, void* ret, void** args, char* err, std::size_t len) { \
        return replibuild_force::fn<replibuild_force::fn_of<__VA_ARGS__>::type>::invoke(f, ret, args, err, len); } }
"""

"""
    unit_text(headers, rows) -> String

The unit: one `#include` per header, the preamble, and one `RB_OWN_ROW` line
per row, `RB_OWN_STRING_ROW` for a `string` row (after `STRING_PREAMBLE`,
which only a unit with one has), `RB_OWN_FN_ROW` for a `function` row (after
`FN_PREAMBLE`, likewise) and `RB_OWN_VIEW_ROW` for a `view` row (after
`VIEW_PREAMBLE`, likewise) and `RB_OWN_ARRAY_ROW` for an `array` row (after
`ARRAY_PREAMBLE`, likewise; `row_kind`), and `RB_OWN_FIXED_ROW` for a `fixed`
row and `RB_OWN_ARRAY_FIXED_ROW` for an `array` row whose leaf may be a fixed
array (after `FIXED_PREAMBLE`, likewise; `states_fixed`), and `RB_OWN_PTR_ROW`
for a `pointer` row (after `PTR_PREAMBLE`, likewise), `RB_OWN_LIST_ROW` for
a `list` row (after `LIST_PREAMBLE`, likewise), `RB_OWN_CTR_ROW` for a
`container` row (after `CONTAINER_PREAMBLE`, likewise), `RB_OWN_TUPLE_ROW` for a `tuple`
row (after `TUPLE_PREAMBLE`, likewise), `RB_OWN_VAL_ROW` for a `values`
row (after `VALUES_PREAMBLE`, likewise), and `RB_OWN_STREAM_ROW` for a
`stream` row (after `STREAM_PREAMBLE`, likewise). A member's rows are written after
`MEMBER_PREAMBLE`: `RB_OWN_CELL_ROW`, `RB_OWN_SEEN_ROW` (with a fixed array's facts on
the same line, where the member is one), `RB_OWN_PTR_SEEN_ROW`, and a
line of its own for the function that writes one (`row_sets`). A row that lost its copy
or its move (`row_lost`) is written after all the others, by the same macros
(`LOST_PREAMBLE`). Every row is exactly one
line (two with that one, both with the row's number), which is how a compiler
diagnostic is traced back to its row (`row_of_line`).
"""
function unit_text(headers::AbstractVector, rows::AbstractVector)::String
    io = IOBuffer()
    println(io, "// Auto-generated by RepliBuild: what the compiler says about each type this library")
    println(io, "// returns or takes by value and will not copy bytewise, and the functions that end,")
    println(io, "// copy and move one.")
    for h in headers
        hs = String(h)
        println(io, startswith(hs, "<") ? "#include $hs" : "#include \"$hs\"")
    end
    println(io)
    print(io, PREAMBLE)
    println(io)
    if any(r -> get(r, "string", false) == true, rows)
        print(io, STRING_PREAMBLE)
        println(io)
    end
    if any(r -> get(r, "function", false) == true, rows)
        print(io, FN_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :view, rows)
        print(io, VIEW_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :array, rows)
        print(io, ARRAY_PREAMBLE)
        println(io)
    end
    if any(states_fixed, rows)
        print(io, FIXED_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :list, rows)
        print(io, LIST_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :container, rows)
        print(io, CONTAINER_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :tuple, rows)
        print(io, TUPLE_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :values, rows)
        print(io, VALUES_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) in (:text, :texts), rows)
        print(io, TEXT_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :pointer, rows)
        print(io, PTR_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :conversion, rows)
        print(io, CONV_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :exception, rows)
        print(io, EXC_PREAMBLE)
        println(io)
    end
    if any(r -> row_kind(r) === :stream, rows)
        print(io, STREAM_PREAMBLE)
        println(io)
        any(r -> row_kind(r) === :stream && String(r["expr"]) in STRING_STREAMS, rows) &&
            (print(io, STRING_STREAM_PREAMBLE); println(io))
    end
    seen_ptr(r) = row_kind(r) === :pointer && get(r, "member_only", false) == true
    if any(r -> row_kind(r) in (:cell, :seen) || row_sets(r) !== nothing || seen_ptr(r) || _seen_fixed(r), rows)
        print(io, MEMBER_PREAMBLE)
        any(seen_ptr, rows) && print(io, MEMBER_PTR_ROW)
        println(io)
    end
    whole = [r for r in rows if isempty(row_lost(r))]
    less = [r for r in rows if !isempty(row_lost(r))]
    for r in Iterators.flatten((whole, less))
        if !isempty(less) && r === first(less)
            print(io, "\n", LOST_PREAMBLE)
            foreach(l -> println(io, _lost_line(l)), less)
        end
        from = replace(String(r["from"]), r"[\r\n\\]" => " ")
        kind = row_kind(r)
        row = kind === :string ? "RB_OWN_STRING_ROW" : kind === :function ? "RB_OWN_FN_ROW" :
              kind === :view ? "RB_OWN_VIEW_ROW" :
              kind === :array ? (states_fixed(r) ? "RB_OWN_ARRAY_FIXED_ROW" : "RB_OWN_ARRAY_ROW") :
              kind === :exception ? "RB_OWN_EXC_ROW" : kind === :conversion ? "RB_OWN_CONV_ROW" :
              kind === :stream ? "RB_OWN_STREAM_ROW" : kind === :tuple ? "RB_OWN_TUPLE_ROW" :
              kind === :fixed ? "RB_OWN_FIXED_ROW" : kind === :list ? "RB_OWN_LIST_ROW" :
              kind === :text ? "RB_OWN_TEXT_ROW" : kind === :texts ? "RB_OWN_TEXTS_ROW" :
              kind === :cell ? "RB_OWN_CELL_ROW" : kind === :seen ? "RB_OWN_SEEN_ROW" : seen_ptr(r) ? "RB_OWN_PTR_SEEN_ROW" :
              kind === :values ? "RB_OWN_VAL_ROW" : kind === :container ? "RB_OWN_CTR_ROW" : kind === :pointer ? "RB_OWN_PTR_ROW" : "RB_OWN_ROW"
        if _seen_fixed(r)
            println(io, "RB_OWN_SEEN_ROW($(Int(r["id"])), $(r["expr"])) ",
                    "RB_OWN_FIXED_FACTS($(Int(r["id"])), replibuild_force::fixed_of<$(r["expr"])>::type)   // $from")
            continue
        end
        println(io, "$(row)($(Int(r["id"])), $(r["expr"]))   // $from")
        sets = row_sets(r)
        sets === nothing || println(io, "RB_OWN_SET$(sets === :text ? "TEXT" : "OBJ")_ROW($(Int(r["id"])), $(r["expr"]))")
    end
    return String(take!(io))
end

"The row id each line of the unit states."
function row_of_line(text::AbstractString)::Dict{Int,Int}
    rows = Dict{Int,Int}()
    for (i, line) in enumerate(split(text, '\n'))
        m = match(r"^RB_(?:OWN|ASK)_(?:STRING_|FN_|VIEW_|ARRAY_|ARRAY_FIXED_|FIXED_|LIST_|CTR_|TUPLE_|VAL_|PTR_|STREAM_|CELL_|SEEN_|PTR_SEEN_|SETTEXT_|SETOBJ_|EXC_|CONV_|TEXT_|TEXTS_)?ROW\((\d+),", line)
        m === nothing || (rows[i] = parse(Int, m.captures[1]))
    end
    return rows
end

"""
    facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per row id: `(size, align, flags)`, read off the
mangled names of the `replibuild_force::own_facts<n, size, align, flags>`
instantiations it defines.
"""
function facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:size, :align, :flags),Tuple{Int,Int,Int}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force9own_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing && continue
        out[parse(Int, m.captures[1])] = (size = parse(Int, m.captures[2]), align = parse(Int, m.captures[3]),
                                         flags = parse(Int, m.captures[4]))
    end
    return out
end

"""
    ptr_facts(ir_path) -> Dict{Int,Int}

What the compiled unit states per `pointer` row id: the flags in the mangled
name of the `replibuild_force::ptr_facts<n, flags>` instantiation it defines
(`PTR_IS`, `PTR_GET`, `PTR_CONST`; `PTR_PREAMBLE`).
"""
function ptr_facts(ir_path::AbstractString)
    out = Dict{Int,Int}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force9ptr_factsIL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing && continue
        out[parse(Int, m.captures[1])] = parse(Int, m.captures[2])
    end
    return out
end

# What a `pointer` row's flags say (`own_ptr<T>::flags` in `PTR_PREAMBLE`).
const PTR_IS    = 0x01   # `operator->` or `get()` gives a pointer to an object of a class
const PTR_GET   = 0x02   # ...found by `get()`, not `operator->`
const PTR_CONST = 0x04   # ...and that class is `const`

"""
    ptr_types(ir_path; demangle) -> Dict{Int,String}

The class each `pointer` row id says its type points at, as C++ writes it
(`sp::Box`): the second argument of the `replibuild_force::ptr_type<n, E>`
instantiation the compiled unit defines, read from the symbol's demangled
name, as `arr_leaves` reads an array's leaf. A row whose symbol the demangler
cannot read has no entry, and neither has one that points at nothing (`void`).
"""
function ptr_types(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,String}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force8ptr_typeIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        dm === nothing && continue
        m = match(r"ptr_type<(.*)>\(\)\s*$"s, String(dm))
        m === nothing && continue
        parts = Compiler._split_depth0_commas(String(m.captures[1]))
        length(parts) >= 2 || continue
        t = String(strip(join(parts[2:end], ", ")))
        (isempty(t) || t == "void") && continue
        out[parse(Int, s.captures[2])] = t
    end
    return out
end

"""
    view_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `view` row id: `(version, flags)`, read off the
mangled name of the `replibuild_force::view_facts<n, version, flags>`
instantiation it defines (`VIEW_IS` when the row's type is a view of characters,
`VIEW_PREAMBLE`).
"""
function view_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :flags),Tuple{Int,Int}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force10view_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing && continue
        out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]), flags = parse(Int, m.captures[3]))
    end
    return out
end

"""
The convention a `view` row's two functions follow (`VIEW_PREAMBLE`): what they
take and answer, and what the flags mean. The unit states it in each row's facts
and the metadata's `views` entry carries it as `version`; an entry without one is
of convention 1, which had the builder alone. `RepliBuild.StdStrings` serves the
numbers it knows (`VIEW_SERVED`). Change any of those and this number changes with it.
"""
const VIEW_VERSION = 2

# What a `view` row's flags say (`own_view<T>::flags` in `VIEW_PREAMBLE`).
const VIEW_IS = 0x01     # the row's type is a view of characters a wrapper can build

"""
    arr_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `array` row id: `(version, flags, codes)`,
read off the mangled names of the `replibuild_force::arr_facts<n, version,
flags, arr_codes<…>>` instantiations it defines (`ARRAY_PREAMBLE`). `codes` is
empty for a type the compiler says is no array.
"""
function arr_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :flags, :codes),Tuple{Int,Int,Vector{Int}}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force9arr_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)ENS_9arr_codesIJ((?:L[a-z]\d+E)*)EEEEEvv\"?\(", line)
        m === nothing && continue
        codes = Int[parse(Int, c.captures[1]) for c in eachmatch(r"L[a-z](\d+)E", m.captures[4])]
        out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]), flags = parse(Int, m.captures[3]),
                                         codes = codes)
    end
    return out
end

"""
    arr_leaves(ir_path; demangle) -> Dict{Int,String}

The leaf type each `array` row id states, as C++ writes it
(`Clipper2Lib::Point<long>`): the second argument of the
`replibuild_force::arr_leaf<n, leaf>` instantiation the compiled unit defines,
read from the symbol's demangled name. The whole symbol is demangled, never
the type cut out of it: a mangled name's substitutions count from its start.
A row whose symbol the demangler cannot read has no entry, and neither has a
type that is no array (its leaf is `void`).
"""
function arr_leaves(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,String}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force8arr_leafIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        dm === nothing && continue
        m = match(r"arr_leaf<(.*)>\(\)\s*$"s, String(dm))
        m === nothing && continue
        parts = Compiler._split_depth0_commas(String(m.captures[1]))
        length(parts) >= 2 || continue
        leaf = String(strip(join(parts[2:end], ", ")))
        (isempty(leaf) || leaf == "void") && continue
        out[parse(Int, s.captures[2])] = leaf
    end
    return out
end

# What an `array` row's `flags` say (`arr<T>::flags` in `ARRAY_PREAMBLE`).
const ARR_IS     = 0x01  # the row's type is a contiguous array
const ARR_BUILDS = 0x02  # one can be built from elements
const ARR_VIEW   = 0x04  # it is a view: it owns no elements
const ARR_TEXT   = 0x08  # its last level is a string that owns its characters
const ARR_PLAIN  = 0x10  # its leaf is trivially copyable
const ARR_WRITES = 0x20  # a const one hands out a pointer its elements can be written through

"Why a type the build asked about is no array a Julia vector is taken for (`checked!`)."
const NOT_AN_ARRAY = "the build's compiler says it is no contiguous array (`data()` of one gives no pointer to " *
                     "its elements, or it has no `size()`)"

"""
    fixed_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per row id that states what a fixed array is
(`states_fixed`): `(version, codes)`, read off the mangled names of the
`replibuild_force::fixed_facts<n, version, fixed_codes<…>>` instantiations it
defines (`FIXED_PREAMBLE`). `codes` is `[levels, N…, size, align, kind]`;
`levels` is 0 for a type the compiler says is no fixed array.
"""
function fixed_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :codes),Tuple{Int,Vector{Int}}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force11fixed_factsIL[a-z](\d+)EL[a-z](\d+)ENS_11fixed_codesIJ((?:L[a-z]\d+E)*)EEEEEvv\"?\(", line)
        m === nothing && continue
        codes = Int[parse(Int, c.captures[1]) for c in eachmatch(r"L[a-z](\d+)E", m.captures[3])]
        out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]), codes = codes)
    end
    return out
end

"""
    fixed_leaves(ir_path; demangle) -> Dict{Int,String}

The leaf type each row that states what a fixed array is names, as C++ writes
it (`double`, `sa::Pt`): the second argument of the
`replibuild_force::fixed_leaf<n, leaf>` instantiation the compiled unit
defines, read from the symbol's demangled name, as `arr_leaves` reads an
array's. A row whose symbol the demangler cannot read has no entry, and
neither has one whose leaf is `void`.
"""
function fixed_leaves(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,String}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force10fixed_leafIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        dm === nothing && continue
        m = match(r"fixed_leaf<(.*)>\(\)\s*$"s, String(dm))
        m === nothing && continue
        parts = Compiler._split_depth0_commas(String(m.captures[1]))
        length(parts) >= 2 || continue
        leaf = String(strip(join(parts[2:end], ", ")))
        (isempty(leaf) || leaf == "void") && continue
        out[parse(Int, s.captures[2])] = leaf
    end
    return out
end

"Why a type the build asked about is no fixed array a Julia tuple is taken for (`checked!`)."
const NOT_FIXED = "the build's compiler says it is no fixed array (a value of it made at compile time does not " *
                  "hold its elements at its own address and say how many, or its bytes are more than those " *
                  "elements, or it is not trivially copyable)"

"""
    fixed_described(codes, leaf) -> Dict{String,Any}

A fixed array as the metadata files it, from what the unit stated
(`fixed_facts`, `fixed_leaves`): `counts`, the number of elements of each
level, outermost first, and `elem`, the leaf's `size`, `align`, `kind` and
`type` (its C++ name, or `nothing` where the demangler could not read it).
"""
function fixed_described(codes::AbstractVector, leaf)
    levels = Int(codes[1])
    return Dict{String,Any}("counts" => Int[Int(c) for c in codes[2:levels+1]],
                            "elem" => Dict{String,Any}("size" => Int(codes[levels + 2]), "align" => Int(codes[levels + 3]),
                                                       "kind" => Int(codes[levels + 4]), "type" => leaf))
end

"""
    list_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `list` row id: `(version, flags, size, align,
kind)`, read off the mangled names of the `replibuild_force::list_facts<n,
version, flags, size, align, kind>` instantiations it defines
(`LIST_PREAMBLE`): the flags (`LIST_IS`, …), then the element's size, alignment
and kind.
"""
function list_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :flags, :size, :align, :kind),NTuple{5,Int}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force10list_factsI((?:L[a-z]\d+E){6})EEvv\"?\(", line)
        m === nothing && continue
        c = Int[parse(Int, x.captures[1]) for x in eachmatch(r"L[a-z](\d+)E", m.captures[1])]
        out[c[1]] = (version = c[2], flags = c[3], size = c[4], align = c[5], kind = c[6])
    end
    return out
end

"""
    list_elems(ir_path; demangle) -> Dict{Int,String}

The element type each `list` row id states, as C++ writes it (`il::Pt`): the
second argument of the `replibuild_force::list_elem<n, E>` instantiation the
compiled unit defines, read from the symbol's demangled name, as `arr_leaves`
reads an array's leaf. A row whose symbol the demangler cannot read has no
entry, and neither has a type that is no such list (`void`).
"""
function list_elems(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,String}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force9list_elemIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        dm === nothing && continue
        m = match(r"list_elem<(.*)>\(\)\s*$"s, String(dm))
        m === nothing && continue
        parts = Compiler._split_depth0_commas(String(m.captures[1]))
        length(parts) >= 2 || continue
        t = String(strip(join(parts[2:end], ", ")))
        (isempty(t) || t == "void") && continue
        out[parse(Int, s.captures[2])] = t
    end
    return out
end

# What a `list` row's `flags` say (`own_list<T>::flags` in `LIST_PREAMBLE`).
const LIST_IS     = 0x01  # the row's type is a list of initial values
const LIST_PLAIN  = 0x02  # its element is trivially copyable
const LIST_COPIES = 0x04  # its element can be copied
const LIST_ENDS   = 0x08  # its element has a destructor to run
const LIST_TEXT   = 0x10  # its element is a string that owns its characters
const LIST_NESTED = 0x20  # its element is such a list itself

# Whether a row was written for its question alone (`view_only`, `array_only`,
# …): never one that also copies a list's elements.
_only(r, what) = get(r, what, false) == true && get(r, "list_elem", false) != true

"Why a type the build asked about is no list of initial values a Julia vector is taken for (`checked!`)."
const NOT_A_LIST = "the build's compiler says it is no list of initial values (`begin()` of one gives no pointer to " *
                   "const elements, or it has no `size()`, or it is more than those two words)"

"""
    fn_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `function` row id: `(version, flags, codes)`,
read off the mangled names of the `replibuild_force::fn_facts<n, version,
flags, fn_codes<…>>` instantiations it defines. `flags` has bit 0 when the
unit can throw a C++ exception and bit 1 when the row's type is a
`std::function`; `codes` is then the return's code and what it leads to, the
arguments' codes, and what each leads to (`FN_PREAMBLE`).
"""
function fn_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :flags, :codes),Tuple{Int,Int,Vector{Int}}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force8fn_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)ENS_8fn_codesIJ((?:L[a-z]\d+E)*)EEEEEvv\"?\(", line)
        m === nothing && continue
        codes = Int[parse(Int, c.captures[1]) for c in eachmatch(r"L[a-z](\d+)E", m.captures[4])]
        out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]), flags = parse(Int, m.captures[3]),
                                         codes = codes)
    end
    return out
end

"""
    fn_types(ir_path) -> Dict{Int,String}

The type each `function` row id named, as the compiler knows it: the mangled
type in the name of the `replibuild_force::fn_type<n, T>` instantiation the
compiled unit defines. Two rows state the same text exactly when their lines
named one type, however each spelled it: the text after the row's number is a
function of the type alone (a number is no substitution candidate, so every
row's type is mangled in the same context).
"""
function fn_types(ir_path::AbstractString)
    out = Dict{Int,String}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force7fn_typeI[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        m = match(r"^_ZN16replibuild_force7fn_typeIL[a-z](\d+)E(.+)EEvv$", s.captures[1])
        m === nothing && continue
        out[parse(Int, m.captures[1])] = String(m.captures[2])
    end
    return out
end

"""
    merged(rows, types) -> (rows, same)

One row per TYPE. `rows` has one row per key (`winners`), and a key is a
spelling: where the compiler says two `function` rows named one type (`types`,
from `fn_types`), one row is kept and the other keys are `same`: `key`,
`c_type` and `ret` of the row that left, and `as`, the key of the row kept.
`metadata` files the kept row's answers under those keys too.

Kept: the key a signature read from the DWARF spells, before one only a
demangled name spells (`inferred`); then the smallest key. So the same
library has the same rows and the same keys whether or not its compiler's
DWARF gave every function its parameters: clang 21 and 22 put a lambda's
class in front of the enclosing function's parameters, the parser then reads
none, and that function alone is described from its demangled name. The row
kept exists for more than its two functions when any of the keys is crossed
by value. A row whose type the unit does not state is left as it is.
"""
function merged(rows::AbstractVector, types::AbstractDict)
    groups = Dict{String,Vector{Any}}()
    for r in rows
        get(r, "function", false) == true || continue
        t = get(types, Int(r["id"]), nothing)
        t === nothing || push!(get!(() -> Any[], groups, String(t)), r)
    end
    kept_for = Dict{String,String}()     # a key that leaves => the key kept for its type
    for t in sort!(collect(keys(groups)))
        g = sort(groups[t]; by = r -> (get(r, "inferred", false) == true, String(r["key"])))
        length(g) > 1 || continue
        keep = g[1]
        for r in g[2:end]
            kept_for[String(r["key"])] = String(keep["key"])
            get(r, "function_only", false) == true || delete!(keep, "function_only")
        end
    end
    isempty(kept_for) && return (rows, Dict{String,Any}[])
    same = Dict{String,Any}[Dict{String,Any}("key" => String(r["key"]), "c_type" => String(get(r, "c_type", r["key"])),
                                             "ret" => get(r, "ret", false) == true, "as" => kept_for[String(r["key"])])
                            for r in rows if haskey(kept_for, String(r["key"]))]
    return (Dict{String,Any}[r for r in rows if !haskey(kept_for, String(r["key"]))], same)
end

# What a `function` row's `flags` say (`fn_flags`, `fn<T>::is` in `FN_PREAMBLE`).
const FN_THROWS = 0x01   # the unit was compiled with exceptions: a made function can throw
const FN_IS     = 0x02   # the row's type is a specialization of `std::function`

"The unit's own strong definitions are its helpers; anything else a header defined."
_foreign_definitions(ir_path::AbstractString)::Vector{String} =
    filter!(s -> !startswith(s, HELPER_PREFIX), Compiler._strong_definitions(ir_path))

"""
    generate(config, cpp_files, plan) -> (cpp_files, plan)

Write the unit for the plan's candidates under the build cache and append it
to `cpp_files`. The plan comes back with `rows` (one per type: the first
candidate that compiles) and `skipped` (a type none of whose candidates
compiled, with the compiler's reason), and with `same`: the keys that are
another key's type spelled another way, which have no row of their own
(`merged`).

The unit is compiled whole. A row a diagnostic names is dropped and the unit
compiled again, unless the error is in its copy or its move, which it then loses
(`lose_parts!`), or in what its kind adds (`demote_containers!`); when no row is named, each row is tried alone.
The include block is compiled before any row is judged and, where it does not
compile, settled (`Compiler._settle_include_block`). A header that DEFINES functions with external linkage is an
implementation file the library's own unit already includes: it leaves the
unit too, since linking it twice is "multiple definition of"
(`Compiler._strong_definitions`): each header is asked by itself, then, where
the unit still defines one, in the unit's own include block
(`Compiler._defining_headers_in_block`). With no candidate, or none left, `cpp_files`
is returned as given and a stale unit removed.
"""
function generate(config, cpp_files::Vector{String}, plan::AbstractDict;
                  provides::Union{Nothing,AbstractSet{String}} = nothing,
                  late_headers::AbstractSet{String} = Set{String}())
    rows = Dict{String,Any}[Dict{String,Any}(r) for r in get(plan, "candidates", Any[])]
    skipped = Dict{String,Any}[Dict{String,Any}(r) for r in get(plan, "skipped", Any[])]
    cache_dir = Compiler.get_cache_path(config)
    mkpath(cache_dir)
    path = Compiler._own_unit_path(config)
    same = Dict{String,Any}[]            # the keys that are another key's type (`merged`)
    done(files) = (files, Dict{String,Any}("rows" => winners(rows), "skipped" => skipped, "same" => same,
                                           "conversions" => get(plan, "conversions", Any[])))
    if isempty(rows) || config.wrap.language != :cpp
        rm(path; force = true)
        empty!(rows)
        return done(cpp_files)
    end

    # A header source (`[compile] header_sources`) is compiled once, by itself:
    # no row's line includes it.
    units = Compiler._header_source_paths(config)
    isempty(units) || for r in rows
        r["headers"] = String[String(h) for h in r["headers"] if !Compiler._is_header_source(units, String(h))]
    end
    probe = joinpath(cache_dir, "replibuild_own_probe.cpp")
    probe_ir = joinpath(cache_dir, "replibuild_own_probe.ll")
    shim_headers = String[String(h) for h in config.wrap.shim_headers]
    row_headers(some = rows) = sort!(unique(String[String(h) for r in some for h in r["headers"]]))
    # A header that only defines a record's members comes last (`Compiler._include_block`).
    # Settled where that does not compile (`Compiler._settle_include_block`).
    planned_headers() = Compiler._include_block(shim_headers, row_headers(), late_headers)
    function headers_compile(hs, tag)
        p = joinpath(cache_dir, "replibuild_own_probe_c$(tag).cpp")
        (hok, hout) = Compiler._unit_probe(config, p, unit_text(hs, Any[]))
        rm(p; force = true)
        return hok ? nothing : Compiler._first_error_line(hout)
    end
    block = Compiler._UnitBlock(headers_compile)
    headers() = Compiler._unit_block!(block, planned_headers())
    why = Dict{String,String}()          # key => the last reason one of its rows was dropped
    function drop!(reason_of)
        keep = Dict{String,Any}[]
        for (k, r) in enumerate(rows)
            reason = reason_of(k, r)
            reason === nothing ? push!(keep, r) : (why[String(r["key"])] = reason)
        end
        rows = keep
        return
    end
    # Each header alone beside the umbrella; `judge` says what is wrong with
    # one, or `nothing`. A bad header leaves the umbrella and every row.
    # A late header (one that only defines a class's members) is judged after
    # its class's headers (`Compiler._header_context`); for what it defines,
    # only for what they do not define by themselves (`excuse`).
    function drop_headers!(judge, tag; excuse::Bool = false)
        bad = Dict{String,String}()
        kept = String[]
        for (i, h) in enumerate(copy(shim_headers))
            v = judge(vcat(kept, [h]), "$(tag)u$(i)")
            v === nothing ? push!(kept, h) : (bad[h] = v)
        end
        empty!(shim_headers)
        append!(shim_headers, kept)
        hs = row_headers()
        verdict = Vector{Union{Nothing,String}}(nothing, length(hs))
        Threads.@threads for i in eachindex(hs)
            ctx = Compiler._header_context(hs[i], rows, late_headers)
            verdict[i] = judge(vcat(shim_headers, ctx, [hs[i]]), "$(tag)h$(i)")
            (excuse && verdict[i] !== nothing && !isempty(ctx) &&
             judge(vcat(shim_headers, ctx), "$(tag)x$(i)") !== nothing) && (verdict[i] = nothing)
        end
        for i in eachindex(hs)
            verdict[i] === nothing || (bad[hs[i]] = verdict[i])
        end
        return leave_out!(bad)
    end
    function leave_out!(bad)
        isempty(bad) && return false
        filter!(h -> !haskey(bad, h), shim_headers)
        for r in rows
            r["headers"] = String[h for h in r["headers"] if !haskey(bad, h)]
        end
        return true
    end
    # What the headers define that is the library's own, or `nothing` where
    # they do not compile.
    # Runs in several threads at once (`drop_headers!`,
    # `Compiler._defining_headers_in_block`), so everything it assigns is its
    # own: unmarked, `ok` was this function's `ok` below, one variable for
    # every thread, and a header was judged by another header's compile.
    definitions_of(hs, tag) = begin
        local p, ir, ok, found
        p = joinpath(cache_dir, "replibuild_own_probe_$(tag).cpp")
        ir = joinpath(cache_dir, "replibuild_own_probe_$(tag).ll")
        (ok, _) = Compiler._unit_probe(config, p, unit_text(hs, Any[]); ir = ir)
        found = ok && isfile(ir) ? _foreign_definitions(ir) : nothing
        rm(p; force = true)
        rm(ir; force = true)
        found
    end
    # `nothing`, too, for a header that does not compile here: it is not
    # judged, and `drop_defining_in_block!` is what judges it.
    defines(hs, tag) = (found = definitions_of(hs, tag); found === nothing || isempty(found) ? nothing : first(found))
    left_out = Set{String}()
    function drop_defining_in_block!()
        bad = Compiler._defining_headers_in_block(definitions_of, headers())
        union!(left_out, keys(bad))
        return leave_out!(bad)
    end

    # What every row left loses, each compiled apart (`blamed_alone`).
    function lose_alone!()
        hs = headers()
        lose_parts!(rows, blamed_alone(rows) do some, round, k
            p = joinpath(cache_dir, "replibuild_own_probe_l$(round)_$(k).cpp")
            text = unit_text(hs, some)
            (rok, rout) = Compiler._unit_probe(config, p, text)
            rm(p; force = true)
            rok ? nothing : blamed_parts(rout, p, text)
        end)
    end

    # What the compiler says of `some` rows' types as containers that give values
    # (`values_question`). A line that does not compile is a type that is none.
    function values_stated(some)
        p = joinpath(cache_dir, "replibuild_own_probe_v.cpp")
        ir = joinpath(cache_dir, "replibuild_own_probe_v.ll")
        stated = nothing
        left = some
        for _ in 1:3
            isempty(left) && break
            text = values_question(headers(), left)
            (vok, out) = Compiler._unit_probe(config, p, text; ir = ir)
            vok && (stated = val_facts(ir); break)
            bad = Compiler._unit_bad_lines(out, p)
            ids = row_of_line(text)
            named = Set{Int}(ids[line] for (line, _) in bad if haskey(ids, line))
            isempty(named) && break
            left = [r for r in left if !(Int(r["id"]) in named)]
        end
        rm(p; force = true)
        rm(ir; force = true)
        return stated === nothing ? val_facts("") : stated
    end

    # The include block by itself first: a header that does not compile in it
    # puts its errors on the lines of rows that are fine. Where it has to be
    # settled, the headers only an exception class's or a member's row brings are
    # settled after the others, and cost those nothing.
    function settle_headers!()
        added(r) = row_kind(r) === :exception || _is_member_key(r["key"])
        bad = Compiler._settle_block!(block, planned_headers(),
                                      () -> [shim_headers,
                                             Compiler._include_block(String[], row_headers(filter(!added, rows)), late_headers),
                                             Compiler._include_block(String[], row_headers(filter(added, rows)), late_headers)])
        isempty(bad) && return
        println("  ownership unit: ", Compiler._left_out_line(bad))
        leave_out!(bad)          # a row another header declares the type of still compiles
        return
    end
    settle_headers!()

    ok = false
    msg = ""
    tried_alone = false
    losses = 0
    conversions_asked = false
    for pass in 1:3
        tries = 0
        while (tries += 1) <= 12
            isempty(rows) && break
            text = unit_text(headers(), rows)
            (ok, out) = Compiler._unit_probe(config, probe, text; ir = probe_ir)
            # What a container holds gets rows of its own once the compiler has
            # said what that is, and the unit is compiled again (`add_parts!`).
            ok && add_parts!(rows, probe_ir) && (ok = false; continue)
            # ...and one whose elements have no address gets other functions.
            ok && ask_values!(values_stated, rows, probe_ir) && (ok = false; continue)
            # A type that looked like a view of characters and owns them is asked about as text.
            ok && ask_as_text!(rows, probe_ir) && (ok = false; continue)
            # What makes one smart pointer from another is written with the lines the
            # two types' own rows were judged right with.
            if ok && !conversions_asked
                conversions_asked = true
                add_conversion_rows!(rows, get(plan, "conversions", ())) && (ok = false; continue)
            end
            ok && break
            bad = Compiler._unit_bad_lines(out, probe)
            ids = row_of_line(text)
            named = Dict{Int,String}(ids[line] => reason for (line, reason) in bad if haskey(ids, line))
            if !isempty(named)
                # An error in a row's copy or move says that C++ cannot do that, and
                # the row is compiled again without it (`OwnershipLosses.jl`). Each row
                # loses each once, so this is no try of its own; and where the compiler
                # names them one at a time, the rows are asked apart.
                if lose_parts!(rows, blamed_parts(out, probe, text))
                    tries -= 1
                    (losses += 1) % 3 == 0 && lose_alone!()
                    continue
                end
                demote_containers!(rows, named) && continue
                drop!((_, r) -> haskey(named, Int(r["id"])) ? "does not compile: $(named[Int(r["id"])])" : nothing)
            elseif !tried_alone
                tried_alone = true
                hs = headers()
                all_rows = rows
                verdicts = Compiler._alone_verdicts(length(all_rows)) do g, round, k
                    p = joinpath(cache_dir, "replibuild_own_probe_r$(round)_$(k).cpp")
                    (rok, rout) = Compiler._unit_probe(config, p, unit_text(hs, all_rows[g]))
                    rm(p; force = true)
                    rok ? nothing : Compiler._first_error_line(rout)
                end
                drop!((k, _) -> verdicts[k] === nothing ? nothing : "does not compile: $(verdicts[k])")
            else
                msg = Compiler._first_error_line(out)
                break
            end
        end
        (ok && pass < 3 && isfile(probe_ir) && !isempty(_foreign_definitions(probe_ir))) || break
        (pass == 1 && drop_headers!(defines, "d"; excuse = true)) || drop_defining_in_block!() || break
        settle_headers!()
        ok = false
        tried_alone = false          # another include block: its rows are judged afresh
    end
    isempty(left_out) ||
        println("  ownership unit: left out $(length(left_out)) header(s) that define what the library's own unit defines: ",
                join(sort!(String[basename(h) for h in left_out]), ", "))
    if !ok && !isempty(rows)
        drop!((_, _) -> "the unit did not compile: $msg")
    end
    if ok && isfile(probe_ir)
        left = _foreign_definitions(probe_ir)
        isempty(left) ||
            drop!((_, _) -> "the unit would define a function the library's own unit defines ($(Compiler._demangled_or_self(first(left))))")
    end
    # A type whose functions reach a symbol nothing the library loads with
    # defines is refused alone, before the relink (`unreached`): one such
    # type cost the library the whole unit.
    if ok && provides !== nothing && isfile(probe_ir) && !isempty(rows)
        reach = Compiler._unit_reach(Compiler._ir_symbol_graph(probe_ir), provides)
        # (One that only its copy or its move reaches is lost to that alone.)
        for r in rows, part in LOSABLE
            (unreached(reach, r) === nothing || reach(String[helper(part, Int(r["id"]))]) === nothing) ||
                lose_parts!([r], Dict(Int(r["id"]) => Set([part])))
        end
        drop!((_, r) -> unreached(reach, r))
    end
    # The type each `function` row named, before the IR that says so goes.
    types = (ok && isfile(probe_ir)) ? fn_types(probe_ir) : Dict{Int,String}()
    rm(probe; force = true)
    rm(probe_ir; force = true)

    # One row per key: its best candidate that compiled. A key with none
    # left is skipped with the reason its last candidate was dropped for.
    best = winners(rows)
    have = Set{String}(String(r["key"]) for r in best)
    for key in sort!(collect(keys(why)))
        key in have || push!(skipped, Dict{String,Any}("key" => key, "reason" => why[key]))
    end
    # The include block the rows were judged with, whole: a row may compile
    # only because another candidate's header declares what it names (a
    # function's return named beside the type's own header), and the block
    # of the winners alone would leave that header out.
    judged_with = headers()
    # ...and one row per type: two keys the compiler says are one type are
    # two spellings of it, and the unit asks about it once.
    (rows, same) = merged(best, types)
    for r in rows
        haskey(r, "demoted") && println("  ownership unit: C++ `$(r["key"])` is held and ended, and no Julia value is made of it: the " *
                                        "functions that would do not compile: $(r["demoted"])")
    end
    if isempty(rows)
        rm(path; force = true)
        return done(cpp_files)
    end
    Compiler._write_if_changed(path, unit_text(judged_with, rows))
    return done(vcat(cpp_files, [path]))
end

"""
    unreached(reach, row) -> Union{Nothing,String}

Why the row cannot be linked into the library, or `nothing`: the first name
its functions (`row_helpers`) reach, through the unit's own definitions, that
nothing the library loads with defines (`reach`, `Compiler._unit_reach` over
the probe's IR against `Compiler._library_provides`). A class declared in one
header whose destructor or copy constructor is defined, `inline`, in another
the unit did not include (yaml-cpp's `YAML::Node`, `node/impl.h`) is the
case: its row names a member defined nowhere, and the relink of the whole
unit failed on that one symbol.
"""
function unreached(reach, r::AbstractDict)::Union{Nothing,String}
    x = reach(String[helper(k, Int(r["id"])) for k in row_helpers(r) if !(k in row_lost(r))])
    x === nothing && return nothing
    dm = Compiler._demangle(x)
    return "its C++ functions (ending, copying or moving one) need `$(dm === nothing ? x : dm)`, which nothing " *
           "the library loads with defines; if a header of the library defines it, name that header (the " *
           "library's umbrella header) in [wrap] shim_headers"
end

"The first row of each key, in the plan's order (best candidate first)."
function winners(rows::AbstractVector)
    seen = Set{String}()
    out = Dict{String,Any}[]
    for r in rows
        key = String(r["key"])
        key in seen && continue
        push!(seen, key)
        push!(out, r)
    end
    return out
end

function _refuse!(plan::AbstractDict, reason_of)
    kept = Dict{String,Any}[]
    for r in get(plan, "rows", Any[])
        reason = reason_of(r)
        reason === nothing ? push!(kept, r) :
            push!(plan["skipped"], Dict{String,Any}("key" => r["key"], "reason" => reason))
    end
    plan["rows"] = kept
    return plan
end

"""
    checked!(plan, ir_path) -> plan

Each row takes the facts the compiled unit at `ir_path` states for it (`size`,
`align`, `flags`). A row moves to `skipped` when the unit states none or does
not define its functions (`row_helpers`: three, four for a `string` row), when
the line named a reference, or when the compiler's size is not the one DWARF
gives the type the row is filed under: the line then named some other type,
and its helpers are not this one's. A `function` row also takes what the unit
states about its call (`fn_facts`); one the compiler says is no
`std::function` keeps its three functions when something crosses the type by
value, and is skipped when the row was written for the two alone. A `view`
row takes the compiler's answer the same way (`view_facts`): one that is no
view of characters keeps its three functions when something crosses the type
by value, and is skipped when the row was written for the builder alone. So
does an `array` row (`arr_facts`, `arr_leaves`): what the compiler found is
kept as `arr` (the convention's version, the flags, the codes, the leaf's
type); one that is no array keeps its three functions when something crosses
the type by value and is skipped when the row was written for the two alone,
and either way the plan's `not_arrays` names it with the reason. A row that
states what a fixed array is (`states_fixed`) takes the compiler's answer as
`fixed_desc` (`fixed_described`); a `fixed` row the compiler says is no fixed
array is named in the plan's `not_fixed_arrays`, and skipped when it was
written for its facts alone. An array row whose leaf is no fixed array is
kept as it is: the leaf is then whatever else it is. A `pointer` row takes
what the compiler says it points at as `ptr` (`ptr_facts`, `ptr_types`: the
class's C++ name, whether `get()` found it, whether it is `const`); one that
is no smart pointer is kept as a plain row. A `list` row takes the compiler's
answer as `list_desc` (`list_facts`, `list_elems`); one that is no list of
initial values is named in the plan's `not_lists` and skipped when it was
written for its function alone. A `container` row takes the compiler's answer as
`ctr_desc` (`container_described`); one that is no container is named in the
plan's `not_containers`, and skipped when it was written for its functions alone.
A `stream` row has none of this:
it takes which standard stream its type is (`strm_facts`), and is skipped when
the compiler says it is neither.
"""
function checked!(plan::AbstractDict, ir_path::AbstractString; demangle = Compiler._demangle)
    stated = facts(ir_path)
    fn_stated = fn_facts(ir_path)
    view_stated = view_facts(ir_path)
    arr_stated = arr_facts(ir_path)
    arr_leaf = isempty(arr_stated) ? Dict{Int,String}() : arr_leaves(ir_path; demangle)
    not_arrays = get!(() -> Dict{String,Any}[], plan, "not_arrays")
    fix_stated = fixed_facts(ir_path)
    fix_leaf = isempty(fix_stated) ? Dict{Int,String}() : fixed_leaves(ir_path; demangle)
    not_fixed = get!(() -> Dict{String,Any}[], plan, "not_fixed_arrays")
    ptr_stated = ptr_facts(ir_path)
    exc_stated = exc_facts(ir_path)
    conv_stated = conv_facts(ir_path)
    text_stated = text_facts(ir_path)
    ptr_class = isempty(ptr_stated) ? Dict{Int,String}() : ptr_types(ir_path; demangle)
    list_stated = list_facts(ir_path)
    list_type = isempty(list_stated) ? Dict{Int,String}() : list_elems(ir_path; demangle)
    not_lists = get!(() -> Dict{String,Any}[], plan, "not_lists")
    strm_stated = strm_facts(ir_path)
    ctr_stated = ctr_facts(ir_path)
    ctr_named = isempty(ctr_stated) ? Dict{Int,Vector{String}}() : ctr_types(ir_path; demangle)
    val_stated = val_facts(ir_path)
    val_named = isempty(val_stated) ? Dict{Int,Vector{String}}() : val_types(ir_path; demangle)
    not_containers = get!(() -> Dict{String,Any}[], plan, "not_containers")
    tup_stated = tuple_facts(ir_path)
    tup_named = isempty(tup_stated) ? Dict{Int,Vector{String}}() : tuple_types(ir_path; demangle)
    cell_stated = cell_facts(ir_path)
    cell_named = isempty(cell_stated) ? Dict{Int,String}() : cell_types(ir_path; demangle)
    (defined, _) = isfile(ir_path) ? Compiler._ir_defined_declared(ir_path) : (Set{String}(), Set{String}())
    return _refuse!(plan, r -> begin
        id = Int(r["id"])
        # A `stream` row states facts of its own and has functions of its own.
        row_kind(r) === :stream && return _stream_refusal!(r, strm_stated, defined)
        row_kind(r) === :conversion && return _conversion_refusal!(r, conv_stated, defined)
        f = get(stated, id, nothing)
        f === nothing && return "the compiled unit states nothing for it"
        all(k -> helper(k, id) in defined, row_helpers(r)) ||
            return "the compiled unit does not define its functions"
        (f.flags & REFERENCE) != 0 && return "its line named a reference, not an object"
        # A `function` row: the compiler says whether the line named a
        # `std::function` (a library may have a `function<…>` of its own),
        # and what its call takes and returns.
        if get(r, "function", false) == true
            ff = get(fn_stated, id, nothing)
            if ff !== nothing && (ff.flags & FN_IS) != 0 && ff.version == FN_VERSION && length(ff.codes) >= 2 &&
               iseven(length(ff.codes))
                r["fn"] = Dict{String,Any}("version" => ff.version, "throws" => (ff.flags & FN_THROWS) != 0,
                                           "codes" => ff.codes)
            elseif _only(r, "function_only")
                return "its line named no std::function"
            end
        end
        # A `view` row: the compiler says whether the line named a view of
        # characters (the name only nominated it).
        if row_kind(r) === :view
            vf = get(view_stated, id, nothing)
            if vf !== nothing && vf.version == VIEW_VERSION && (vf.flags & VIEW_IS) != 0
                r["view_is"] = true
            elseif _only(r, "view_only")
                return "its line named no view of characters (built from a `const char*` and a count, " *
                       "read by `data()` and `size()`, trivially copyable)"
            end
        end
        # An `array` row: the compiler says whether the line named a
        # contiguous array (the name only nominated it), and of what.
        if row_kind(r) === :array
            af = get(arr_stated, id, nothing)
            if af !== nothing && (af.flags & ARR_IS) != 0 && af.version == ARRAY_VERSION &&
               length(af.codes) >= 4 && af.codes[1] >= 1 && length(af.codes) == af.codes[1] + 3
                r["arr"] = Dict{String,Any}("version" => af.version, "flags" => af.flags, "codes" => af.codes,
                                            "leaf" => get(arr_leaf, id, nothing))
                let why = _elem_view_refusal!(plan, r, af.flags)
                    why === nothing || return why
                end
            elseif get(r, "elem_view", false) == true
                return _elem_view_refusal!(plan, r, 0)
            else
                get(r, "member_only", false) == true || push!(not_arrays, Dict{String,Any}("key" => String(get(r, "array_key", r["key"])), "reason" => NOT_AN_ARRAY))
                _only(r, "array_only") && return NOT_AN_ARRAY
            end
        end
        # A fixed array, its own type's or its leaf's: the compiler says
        # whether the type is one (the name only nominated it), and of what.
        if states_fixed(r)
            xf = get(fix_stated, id, nothing)
            if xf !== nothing && xf.version == FIXED_VERSION && length(xf.codes) >= 5 && xf.codes[1] >= 1 &&
               length(xf.codes) == xf.codes[1] + 4 && all(c -> c >= 1, xf.codes[2:end-1])
                r["fixed_desc"] = fixed_described(xf.codes, get(fix_leaf, id, nothing))
            elseif row_kind(r) === :fixed
                get(r, "member_only", false) == true || push!(not_fixed, Dict{String,Any}("key" => String(get(r, "fixed_key", r["key"])), "reason" => NOT_FIXED))
                _only(r, "fixed_only") && return NOT_FIXED
            end
        end
        # A `list` row: the compiler says whether the line named a list of
        # initial values (the name only nominated it), and of what.
        if row_kind(r) === :list
            lf = get(list_stated, id, nothing)
            if lf !== nothing && (lf.flags & LIST_IS) != 0 && lf.version == LIST_VERSION && lf.size > 0
                r["list_desc"] = Dict{String,Any}("version" => lf.version, "flags" => lf.flags, "size" => lf.size,
                                                  "align" => lf.align, "kind" => lf.kind, "type" => get(list_type, id, nothing))
            else
                push!(not_lists, Dict{String,Any}("key" => String(get(r, "list_key", r["key"])), "reason" => NOT_A_LIST))
                get(r, "list_only", false) == true && return NOT_A_LIST
            end
        end
        # A `container` row: the compiler says whether the type is one (the
        # name or its declarations only nominated it), which kind, and of what.
        if row_kind(r) in (:container, :values)
            d = row_kind(r) === :values ? values_described(get(val_stated, id, nothing), get(val_named, id, nothing)) :
                container_described(get(ctr_stated, id, nothing), get(ctr_named, id, nothing))
            if d !== nothing
                r["ctr_desc"] = d
            else
                get(r, "member_only", false) == true || push!(not_containers, Dict{String,Any}("key" => String(get(r, "container_key", r["key"])), "reason" => NOT_A_CONTAINER))
                _only(r, "container_only") && return NOT_A_CONTAINER
            end
        end
        # A `pointer` row: the compiler says whether the type is a smart
        # pointer (the name or a declaration only nominated it), and to what.
        # One that is none keeps its three functions: something crosses it by
        # value.
        if row_kind(r) === :pointer
            pf = get(ptr_stated, id, 0)
            t = get(ptr_class, id, nothing)
            ((pf & PTR_IS) != 0 && t !== nothing) &&
                (r["ptr"] = Dict{String,Any}("type" => t, "via" => (pf & PTR_GET) != 0 ? "get" : "operator->",
                                             "const" => (pf & PTR_CONST) != 0))
        end
        # A `tuple` row: whether the compiler says the type is a pair or a tuple of
        # plain data (the name only nominated it), and where each element is.
        if row_kind(r) === :tuple
            why = _tuple_refusal!(r, tup_stated, tup_named, f.size, f.align)
            why === nothing || return why
        end
        # An exception row: whether the compiler says the class is a
        # `std::exception`, and whether the unit can catch one at all.
        if row_kind(r) === :exception
            why = _exception_refusal!(r, get(exc_stated, id, 0))
            why === nothing || return why
        end
        let why = _text_refusal!(plan, r, text_stated)
            why === nothing || return why
        end
        let why = _member_refusal!(r, cell_stated, cell_named)
            why === nothing || return why
        end
        want = get(r, "bytes", nothing)
        (want !== nothing && Int(want) != f.size) &&
            return "the compiler's type is $(f.size) bytes where the library's is $(Int(want)) ($(r["from"]))"
        r["size"] = f.size
        r["align"] = f.align
        r["flags"] = f.flags
        nothing
    end)
end

"Every row refused with `why`: the library was built without the unit."
refused!(plan::AbstractDict, why::AbstractString) =
    _refuse!(plan, _ -> "the library did not build with its ownership unit: $why")

"""
    exported!(plan, runtime) -> plan

A row whose functions (`row_helpers`) are not all among the library's runtime
symbol names (`runtime`; `nothing` is "could not look" and refuses none) moves
to `skipped`: nothing could call them.
"""
function exported!(plan::AbstractDict, runtime)
    runtime === nothing && return plan
    return _refuse!(plan, r -> all(k -> helper(k, Int(r["id"])) in runtime, row_helpers(r)) ? nothing :
                               "the library does not export its functions")
end

# What the metadata says of a type from its row: the compiler's facts and the
# three functions' names.
_type_entry(r, id::Int, flags::Int) = Dict{String,Any}(
    "size" => Int(r["size"]), "align" => Int(r["align"]),
    "ends" => (flags & ENDS) != 0, "copy" => (flags & COPYABLE) != 0,
    "move" => (flags & MOVABLE) != 0, "bitwise" => (flags & BITWISE) != 0,
    "end_symbol" => helper("end", id), "copy_symbol" => helper("copy", id),
    "move_symbol" => helper("move", id), "from" => String(r["from"]))

# ...and, for a smart pointer, what it points at.
function _pointee!(entry::AbstractDict, r, id::Int)
    ptr = get(r, "ptr", nothing)
    ptr isa AbstractDict || return entry
    entry["pointee"] = Dict{String,Any}("type" => String(ptr["type"]), "symbol" => helper("ptr", id),
                                        "via" => String(ptr["via"]), "const" => ptr["const"] == true)
    return entry
end

"""
    metadata(plan, structs, record_abi) -> Dict

The metadata's `ownership`: `types`, the compiler's answer per key (`size`,
`align`, `ends`, `copy`, `move`, `bitwise`, and the three functions' names,
`end_symbol`, `copy_symbol`, `move_symbol`; a `string` row's builder as
`string_symbol`, which GeneratorCpp's `_string_param_plan` reads; a `function`
row's `function`: the convention's `version`, whether a made function can
throw (`throws`), the call's `ret` and `args` as `[code, target]` pairs
(`FN_PREAMBLE`), and `make_symbol` and `call_symbol`; a smart pointer's `pointee`: the class's C++
name as `type`, `symbol`, the function that reads the stored pointer, `via`,
`operator->` or `get`, and `const`), and `skipped`, sorted by
key. A key the plan's `same` says is another key's type has that key's entry
and `same_as`, its name: one type has one row, under every spelling a
signature gives it.

`views`, only where there is one: per key (`FunctionGen.text_view_key`) a type
the compiler says is a view of characters, with the convention's `version`, its
`size` and `align`, `symbol`, the function that builds one, and `read_symbol`, the
one that says where the characters of one are, which GeneratorCpp's
`_view_param_plan` and `_text_view_return_plan` read. A row written for that alone (`view_only`) has no
entry in `types`: a view is its bytes, and nothing about it is held or ended.

`arrays`, only where there is one: per key (`FunctionGen.array_key`) a type the
compiler says is a contiguous array, self-contained: the convention's
`version`, the object's `size` and `align`, `ends`, `copy`, `move` and the
three functions' names as in `types`, `make_symbol` and `data_symbol`, what
the flags say (`builds`, `view`, `text`, `plain`, `writes`), `depth` (the
number of levels), `strides` (the size of an object of each level under the
first) and `leaf` (`size`, `align`, `kind`, and `type`, its C++ name, or
`nothing` where the demangler could not read it), which GeneratorCpp's
`_array_plan` reads. A row written for that alone (`array_only`) has no entry
in `types`. `not_arrays`, only where there is one: the types the build asked
about and the compiler said are no array, each with the reason. An array whose
leaf the compiler says is a fixed array has `leaf["fixed"]`: `counts`, the
number of elements of each level of it, outermost first, and `elem`, its own
leaf's `size`, `align`, `kind` and `type` (`fixed_described`). One whose leaf
the build asked about (`leaf_fixed`) and the compiler said is none has
`leaf["fixed"] = false`; one not asked has no `fixed`.

`fixed_arrays`, only where there is one: per key
(`FunctionGen.fixed_array_key`) a type the compiler says is a fixed array: the
convention's `version`, the object's `size` and `align`, `counts` and `elem`
as above, which GeneratorCpp's `_fixed_param_plan` reads. A row written for
that alone (`fixed_only`) has no entry in `types`. `not_fixed_arrays`, only
where there is one: the types the build asked about and the compiler said are
no fixed array, each with the reason.

`exceptions` and `not_exceptions`, each only where there is one: the classes a
kept exception can be seen as, and the ones the build could not serve, by the
key of their record (`exception_metadata`, ExceptionRows.jl).

`lists`, only where there is one: per key (`FunctionGen.list_key`) a type the
compiler says is a list of initial values: the convention's `version`, the
object's `size` and `align`, `symbol`, the function that makes one, and `elem`:
the element's `size`, `align`, `kind`, `type` (its C++ name, or `nothing` where
the demangler could not read it), and what the flags say of it (`plain`,
`copy`, `ends`, `text`, `list`), which GeneratorCpp's `_list_plan` reads. A row
written for that alone (`list_only`) has no entry in `types`. `elements`, only
where there is one: the classes such a list holds that nothing crosses by value
(`list_elem`), each entry as in `types`. Apart, because `types` says what a
wrapper holds and takes at every other position, and a list somewhere changes
none of those; a class that is plain data, or that C++ cannot copy, has none. `not_lists`, only
where there is one: the types the build asked about and the compiler said are
no such list, each with the reason.

`streams` and `not_streams`, only where there is one: the standard streams a
function takes by reference and the functions that make one, and the types
named like one that take no Julia `IO` (`stream_metadata`).

`containers`, only where there is one: per key (`FunctionGen.container_key`) a type
the compiler says is a container that is no array of plain data: the convention's
`version`, `form` (`CONTAINER_FORMS`), `size`, `align`, `ends`, `copy`, `move` and
the three functions' names as in `types`, `where_symbol`, `make_symbol`,
`assign_symbol`, `builds`, `assigns`, `type`, its C++ name, and `parts`: per part its
`class` (`PART_PLAIN`, …), `size`, `align`, `kind` and `type`, which GeneratorCpp's
`_container_plan` reads. One whose elements are values has the convention
`VALUES_VERSION` and one part of the class `PART_VALUE`, and its three functions are
`valread`, `valmake` and `valassign` (`values_symbols`). `parts`, only where there is one: per C++ name a part that
is a class of its own: an entry as in `arrays`, as in `containers`, or as in
`types`. `not_containers`: the types asked about that are none, each with the
reason.

`element_views` and `not_element_views`, only where there is one: per key
(`FunctionGen.element_view_key`) a type the compiler says is a view of elements, an
entry as in `arrays`; and the ones asked about that are none, each with the reason
(`elem_view_metadata!`).

`tuples` and `not_tuples`, only where there is one: the types the compiler says are a pair or
a tuple of plain data, with where each element is, and the ones asked about that are none
(`tuple_metadata!`).

`conversions` and `not_conversions`, each only where there is one: what makes a smart pointer
a function takes from one to a derived class (`conversion_metadata!`).

`members`, only where a member was asked about: the convention's `version`, `types`, the
answers for the types data members have (`file_member!`), and `skipped`, the rest with
why. A type only a member has is in no table above.

A row is filed under the key `FunctionGen.owned_key` gives its C type in THIS
extraction (`structs`, `record_abi`), which is the one a generator will ask
with. The unit's own debug info can give a type a layout it had none of
before (it emits a copy constructor, and the class's definition with it), and
its key then changes from its spelling to its table entry.
"""
function metadata(plan::AbstractDict, structs, record_abi)
    types = Dict{String,Any}()
    views = Dict{String,Any}()
    arrays = Dict{String,Any}()
    fixed_arrays = Dict{String,Any}()
    elem_views = Dict{String,Any}()
    lists = Dict{String,Any}()
    elements = Dict{String,Any}()
    containers = Dict{String,Any}()
    parts = Dict{String,Any}()
    members = Dict{String,Any}()
    texts = Dict{String,Any}()
    filed = Dict{String,String}()        # a row's key => the key its answers are under
    for r in get(plan, "rows", Any[])
        (haskey(r, "flags") && !(row_kind(r) in (:exception, :tuple))) || continue
        id = Int(r["id"])
        flags = Int(r["flags"])
        if get(r, "view_is", false) == true && get(r, "member_only", false) != true
            views[String(r["key"])] = Dict{String,Any}(
                "version" => VIEW_VERSION, "size" => Int(r["size"]), "align" => Int(r["align"]),
                "symbol" => helper("view", id), "read_symbol" => helper("viewread", id), "from" => String(r["from"]))
        end
        arr = get(r, "arr", nothing)
        if arr isa AbstractDict
            codes = Int[Int(c) for c in arr["codes"]]
            depth = codes[1]
            aflags = Int(arr["flags"])
            arrays[String(get(r, "array_key", r["key"]))] = Dict{String,Any}(
                "version" => Int(arr["version"]), "size" => Int(r["size"]), "align" => Int(r["align"]),
                "ends" => (flags & ENDS) != 0, "copy" => (flags & COPYABLE) != 0, "move" => (flags & MOVABLE) != 0,
                "end_symbol" => helper("end", id), "copy_symbol" => helper("copy", id),
                "move_symbol" => helper("move", id),
                "make_symbol" => helper("arrmake", id), "data_symbol" => helper("arrdata", id),
                "builds" => (aflags & ARR_BUILDS) != 0, "view" => (aflags & ARR_VIEW) != 0,
                "text" => (aflags & ARR_TEXT) != 0, "plain" => (aflags & ARR_PLAIN) != 0,
                "writes" => (aflags & ARR_WRITES) != 0,
                "depth" => depth, "strides" => codes[2:depth],
                "leaf" => Dict{String,Any}("size" => codes[depth + 1], "align" => codes[depth + 2],
                                           "kind" => codes[depth + 3], "type" => get(arr, "leaf", nothing)),
                "from" => String(r["from"]))
            # Its leaf is a fixed array: how many of what (`FIXED_PREAMBLE`).
            # `false` where the build asked and the compiler said it is none.
            xd = get(r, "fixed_desc", nothing)
            xd isa AbstractDict ? (arrays[String(get(r, "array_key", r["key"]))]["leaf"]["fixed"] = deepcopy(xd)) :
            states_fixed(r) && (arrays[String(get(r, "array_key", r["key"]))]["leaf"]["fixed"] = false)
        end
        xd = get(r, "fixed_desc", nothing)
        if xd isa AbstractDict && row_kind(r) === :fixed && !_seen_fixed(r)
            fixed_arrays[String(get(r, "fixed_key", r["key"]))] = merge!(Dict{String,Any}(
                "version" => FIXED_VERSION, "size" => Int(r["size"]), "align" => Int(r["align"]),
                "from" => String(r["from"])), deepcopy(xd))
        end
        ld = get(r, "list_desc", nothing)
        if ld isa AbstractDict
            has(bit) = (Int(ld["flags"]) & bit) != 0
            lists[String(get(r, "list_key", r["key"]))] = Dict{String,Any}(
                "version" => Int(ld["version"]), "size" => Int(r["size"]), "align" => Int(r["align"]),
                "symbol" => helper("listmake", id),
                "elem" => Dict{String,Any}("size" => Int(ld["size"]), "align" => Int(ld["align"]), "kind" => Int(ld["kind"]),
                                           "type" => ld["type"], "plain" => has(LIST_PLAIN), "copy" => has(LIST_COPIES),
                                           "ends" => has(LIST_ENDS), "text" => has(LIST_TEXT), "list" => has(LIST_NESTED)),
                "from" => String(r["from"]))
        end
        file_elem_view!(elem_views, r, arrays)
        file_text!(texts, r, id, flags) && continue
        file_member!(members, r, id, flags, arrays) && continue
        haskey(r, "ctr_desc") && !haskey(r, "part_name") &&
            (containers[String(get(r, "container_key", r["key"]))] = container_entry(r, id, flags))
        if haskey(r, "part_name")
            # What a container holds (`add_parts!`): an array, a container, or a
            # class with the functions that copy and end one.
            name = String(r["part_name"])
            parts[name] = haskey(r, "ctr_desc") ? container_entry(r, id, flags) :
                          haskey(r, "arr") ? pop!(arrays, String(r["array_key"])) : _type_entry(r, id, flags)
            _pointee!(parts[name], r, id)
            continue
        end
        if get(r, "list_elem", false) == true
            ((flags & BITWISE) != 0 || (flags & COPYABLE) == 0) || (elements[String(r["key"])] = _type_entry(r, id, flags))
            continue
        end
        (get(r, "view_only", false) == true || get(r, "array_only", false) == true ||
         get(r, "fixed_only", false) == true || get(r, "list_only", false) == true ||
         get(r, "container_only", false) == true || get(r, "text_only", false) == true ||
         get(r, "convert_only", false) == true) && continue
        key = something(FG.owned_key(String(get(r, "c_type", "")), structs, record_abi;
                                     ret = get(r, "ret", false) == true),
                        String(r["key"]))
        get!(filed, String(r["key"]), key)
        haskey(types, key) && continue
        types[key] = _type_entry(r, id, flags)
        get(r, "string", false) == true && (types[key]["string_symbol"] = helper("string", id))
        _pointee!(types[key], r, id)
        fnf = get(r, "fn", nothing)
        if fnf isa AbstractDict
            codes = Int[Int(c) for c in fnf["codes"]]
            n = (length(codes) - 2) ÷ 2
            types[key]["function"] = Dict{String,Any}(
                "version" => Int(fnf["version"]), "throws" => fnf["throws"] == true,
                "ret" => Int[codes[1], codes[2]],
                "args" => Vector{Int}[Int[codes[2 + i], codes[2 + n + i]] for i in 1:n],
                "make_symbol" => helper("fnmake", id), "call_symbol" => helper("fncall", id))
        end
    end
    # A key that is another key's type spelled another way (`merged`): the
    # same answers and the same functions, and `same_as`, the key they are
    # the answers of, which is the one name a wrapper uses for the type.
    for s in sort!(Any[s for s in get(plan, "same", Any[]) if s isa AbstractDict]; by = s -> String(s["key"]))
        target = get(filed, String(s["as"]), nothing)
        (target === nothing || !haskey(types, target)) && continue
        key = something(FG.owned_key(String(get(s, "c_type", "")), structs, record_abi;
                                     ret = get(s, "ret", false) == true),
                        String(s["key"]))
        haskey(types, key) && continue
        types[key] = merge!(deepcopy(types[target]), Dict{String,Any}("same_as" => target))
    end
    skipped = sort!(Dict{String,Any}[Dict{String,Any}(s) for s in get(plan, "skipped", Any[])
                                     if !haskey(types, String(s["key"])) && !_is_stream_key(s["key"]) && !_is_texts_key(s["key"]) && !startswith(String(s["key"]), EXC_KEY) && !_is_conv_key(s["key"]) &&
                                        !_is_member_key(s["key"]) && !_is_tuple_key(s["key"])];
                    by = s -> String(s["key"]))
    out = Dict{String,Any}("types" => types, "skipped" => skipped)
    isempty(views) || (out["views"] = views)
    isempty(arrays) || (out["arrays"] = arrays)
    not_arrays = Dict{String,Any}[]
    for n in sort!(Any[n for n in get(plan, "not_arrays", Any[]) if n isa AbstractDict]; by = n -> String(n["key"]))
        (haskey(arrays, String(n["key"])) || any(m -> m["key"] == n["key"], not_arrays)) && continue
        push!(not_arrays, Dict{String,Any}("key" => String(n["key"]), "reason" => String(n["reason"])))
    end
    isempty(not_arrays) || (out["not_arrays"] = not_arrays)
    isempty(fixed_arrays) || (out["fixed_arrays"] = fixed_arrays)
    not_fixed = Dict{String,Any}[]
    for n in sort!(Any[n for n in get(plan, "not_fixed_arrays", Any[]) if n isa AbstractDict]; by = n -> String(n["key"]))
        (haskey(fixed_arrays, String(n["key"])) || any(m -> m["key"] == n["key"], not_fixed)) && continue
        push!(not_fixed, Dict{String,Any}("key" => String(n["key"]), "reason" => String(n["reason"])))
    end
    isempty(not_fixed) || (out["not_fixed_arrays"] = not_fixed)
    (exceptions, not_exceptions) = exception_metadata(plan, structs)
    isempty(exceptions) || (out["exceptions"] = exceptions)
    isempty(not_exceptions) || (out["not_exceptions"] = not_exceptions)
    isempty(lists) || (out["lists"] = lists)
    isempty(elements) || (out["elements"] = elements)
    not_lists = Dict{String,Any}[]
    for n in sort!(Any[n for n in get(plan, "not_lists", Any[]) if n isa AbstractDict]; by = n -> String(n["key"]))
        (haskey(lists, String(n["key"])) || any(m -> m["key"] == n["key"], not_lists)) && continue
        push!(not_lists, Dict{String,Any}("key" => String(n["key"]), "reason" => String(n["reason"])))
    end
    isempty(not_lists) || (out["not_lists"] = not_lists)
    (streams, not_streams) = stream_metadata(plan)
    isempty(streams) || (out["streams"] = streams)
    isempty(not_streams) || (out["not_streams"] = not_streams)
    elem_view_metadata!(out, elem_views, plan)
    tuple_metadata!(out, plan)
    text_metadata!(out, texts, plan)
    conversion_metadata!(out, plan)
    let m = members_metadata(members, plan)
        m === nothing || (out["members"] = m)
    end
    return file_containers!(out, containers, parts, plan)
end

include("ExceptionRows.jl")

end # module OwnershipUnit
