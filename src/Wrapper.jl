#!/usr/bin/env julia
# Wrapper.jl - Enterprise-grade Julia binding generation for compiled libraries
# Three-tier wrapping: Basic (symbol-only) → Advanced (header-aware) → Introspective (metadata-rich)

module Wrapper

using Dates
using JSON
using Libdl   # Tier-1 slice symbol pre-flight (GeneratorC._tier1_preflight!)
using SHA     # library identity stamped into every wrapper (Utils._library_sha256)

# Import from parent RepliBuild module
import ..ConfigurationManager: RepliBuildConfig, get_output_path, get_module_name,
                                get_build_path, get_cache_path,
                                enforce_varargs_provenance, with_aot_thunks
import ..Slicer
import ..host_record_abi
import ..ClangJLBridge
import ..OutputSets
import ..BuildBridge
import ..Tools
import ..MLIRNative
import ..DWARFParser
import ..JLCSIRGenerator
import .._read_json
import .._metadata_int
import ..Compiler     # the build's sidecars a wrap report reads (`_instantiated_entries`)
import ..StdStrings   # a std::string return read into a String (GeneratorCpp)
import ..CxxFunctions # what a std::function's call crosses as (GeneratorCpp)
import ..CxxObjects   # the convention of the functions that make one smart pointer from another (ConversionsCpp)
import ..CxxArrays    # the conventions an array's two functions are served under (GeneratorCpp)
import ..CxxTuples    # ...and the ones a pair's or a tuple's description is (TuplesCpp)
import ..CxxTexts     # the conventions the functions of text are served under (TextsCpp)
import ..CxxStreams   # the conventions a stream's five functions are served under (StreamsCpp)
import ..CxxContainers # ...and the ones a container's three are (ContainersCpp)
import ..CxxClasses # `_member_class_name` compares C++ names
import ..CxxMembers # ...and the one the functions of a member are (MembersCpp)
import ..OwnershipUnit # the convention a fixed array's description follows (GeneratorCpp)
import ..CxxOverrides # the convention an object Julia implements follows (VirtualOverrides)
import ..AlignedRecords # the storage Julia cannot align a record to (`_record_storage_align`)
import ..LibraryOpen # the flags the wrapper opens its library with

export wrap_library, wrap_basic, extract_symbols
export TypeRegistry, SymbolInfo, ParamInfo
export TypeStrictness, STRICT, WARN, PERMISSIVE
export is_struct_like, is_enum_like, is_function_pointer_like

# Sub-modules
include("Wrapper/Utils.jl")
include("Wrapper/NameScreen.jl")
include("Wrapper/C/UtilsC.jl")
include("Wrapper/Cpp/UtilsCpp.jl")
include("Wrapper/TypeRegistry.jl")
include("Wrapper/C/TypesC.jl")
include("Wrapper/Cpp/TypesCpp.jl")
include("Wrapper/TypeImports.jl")
include("Wrapper/DispatchLogic.jl")
include("Wrapper/Symbols.jl")
include("Wrapper/C/IdentifiersC.jl")
include("Wrapper/Cpp/IdentifiersCpp.jl")
include("Wrapper/FunctionPointers.jl")
# Tier 1 (llvmcall over bitcode slices) — experimental, `[wrap.tier1] enable`
# defaults false. Isolated so the whole surface is one file to work on, one
# file to revert, and one guarded call to skip. Must precede GeneratorC.jl,
# which calls into it.
include("Wrapper/C/Tier1C.jl")
include("Wrapper/C/GeneratorC.jl")
include("Wrapper/Cpp/ExceptionClasses.jl")
include("Wrapper/Cpp/VirtualOverrides.jl")
include("Wrapper/Cpp/StreamsCpp.jl")
include("Wrapper/Cpp/TakenBeside.jl")
include("Wrapper/Cpp/ConversionsCpp.jl")
include("Wrapper/Cpp/ViewsCpp.jl")
include("Wrapper/Cpp/TextsCpp.jl")
include("Wrapper/Cpp/ComplexCpp.jl")
include("Wrapper/Cpp/TuplesCpp.jl")
include("Wrapper/Cpp/RealsCpp.jl")
include("Wrapper/Cpp/GlobalsCpp.jl")
include("Wrapper/Cpp/GeneratorCpp.jl")
include("Wrapper/Cpp/ContainersCpp.jl")
include("Wrapper/Cpp/MembersCpp.jl")
include("Wrapper/Cpp/MakersCpp.jl")
include("Wrapper/Generator.jl")

end # module Wrapper
