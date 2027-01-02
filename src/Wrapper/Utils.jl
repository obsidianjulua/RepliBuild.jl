# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Internal/compiler types that leak through DWARF but shouldn't be exported.
# The set now lives at package level (RepliBuild.INTERNAL_TYPE_BLOCKLIST) so the
# IR generator — which loads before this module — screens the same types. Kept
# under the old name because it is referenced from six files in Wrapper.
import ..INTERNAL_TYPE_BLOCKLIST
import .._glob_to_regex, .._glob_matcher   # package level: the Builder asks them too
import .._names_unnamed_type, .._place_files, .._without_directories, .._UNNAMED_TYPE_PLACE   # a type spelled by its place
import .._outside_template_args            # a declarator inside template arguments is not the type's
# `nm -D` reads ELF's dynamic symbol table and is a hard error on PE ("File
# format has no dynamic symbol table"). The export directory is the same
# question there — see Builder/Compiler/Symbols.jl's _pe_exported_names.
import ..Compiler: _pe_exported_names, _nm_dynamic_names, _runtime_defined_names,
                   _pe_crt_dll, _link_dir_dlls, _canon_path
# The operator-aware reading of a demangled name (`_operator_spelling`).
import ..Compiler: _operator_token_at, _qualified_name_parts, _demangle
# What an `exclude_symbols` pattern is matched against (no return type).
import ..Compiler: _own_signature
# Which instance of a variable template a global is.
import ..Compiler: _variable_template_args, _demangle_many
const _INTERNAL_TYPE_BLOCKLIST = INTERNAL_TYPE_BLOCKLIST

# The shared derivations, by what they decide. Each file is part of `module Wrapper`;
# no file depends on another at include time.
include("Utils/Identifiers.jl")
include("Utils/FunctionNames.jl")
include("Utils/TypeRenames.jl")
include("Utils/TypeNames.jl")
include("Utils/DefinedNames.jl")
include("Utils/Surface.jl")
include("Utils/Enums.jl")
include("Utils/EmittedTypes.jl")
include("Utils/RecordLayout.jl")
include("Utils/PointeeRecords.jl")
include("Utils/Signatures.jl")
include("Utils/CStrings.jl")
include("Utils/ModuleText.jl")
include("Utils/AotThunks.jl")
include("Utils/Introspection.jl")
include("Utils/Aliases.jl")
include("Utils/Dedup.jl")
include("Utils/Traps.jl")
include("Utils/BlobSetters.jl")
include("Utils/BlobAccessors.jl")
include("Utils/BlockingCalls.jl")
include("Utils/ReturnedLengths.jl")
include("Utils/WideReaders.jl")
include("Utils/MemberConstructors.jl")
