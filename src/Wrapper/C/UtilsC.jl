# =============================================================================
# C UTILITY FUNCTIONS
# =============================================================================

# Helper: sanitize a C type name to a valid Julia struct/type identifier. Two
# types of one library whose names this would make one keep their own underscores
# (`_type_name_plan`, Wrapper/Utils/TypeNames.jl).
_sanitize_c_type_name(name::AbstractString)::String =
    _planned_name(_TYPE_NAMES[], :type, name, _curated_c_type_name)

# C has no scopes, but the build names the unnamed aggregates of two records by
# theirs where they would share a name (`in__s::in_s_v`, `_scope_shared_names!`).
# The text spells it as every emitter's catch-all does, once and here, so a
# member of that type finds its struct.
function _c_type_punctuation(name::AbstractString)::String
    s = replace(string(name), "::" => "_", " "  => "_")
    s = replace(s, "-"  => "minus_")
    s = replace(s, "+"  => "plus_")
    return replace(s, "*"  => "star_")
end

# `own`: every underscore of `name` itself stays (`_own_underscores`).
function _curated_c_type_name(name::AbstractString; own::Bool = false)::String
    own && return _finished_c_type_name(_own_underscores(_c_type_punctuation, name))
    s = _c_type_punctuation(name)
    # Collapse consecutive underscores and trim trailing ones
    s = replace(s, r"_+" => "_")
    # An all-underscore name is a DIFFERENT case from a genuinely empty one and
    # must not share its answer. This function sanitizes enum MEMBER names too
    # (GeneratorC.jl:663), so a C enum spelled `{ _, … }` would otherwise be
    # renamed `_UnknownType` — readable, but silently wrong, and the name no
    # longer matches the header the user is reading from. Restore it as `c__`,
    # the same escape the keyword branch below uses. Plain `_` is not an option:
    # Julia's all-underscore identifiers are write-only, so the member could
    # never be referenced. See the long note in
    # `_sanitize_cpp_type_name` (Wrapper/Cpp/UtilsCpp.jl) — the C++ side had no
    # empty guard at all and emitted invalid Julia; these two must stay in step.
    was_all_underscore = !isempty(s) && all(==('_'), s)
    s = String(rstrip(s, '_'))
    was_all_underscore && (s = "c__")
    return _finished_c_type_name(s)
end

function _finished_c_type_name(s::String)::String
    if !isempty(s) && isdigit(s[1])
        s = "_" * s
    end
    if isempty(s)
        return "_UnknownType"
    end
    if s in ("for", "if", "else", "while", "function", "struct", "end", "module", "using", "import", "export", "return", "continue", "break", "try", "catch", "finally", "macro", "quote", "let", "local", "global", "const", "do", "baremodule", "begin", "elseif", "true", "false", "abstract", "type", "mutable", "primitive")
        s = "c_" * s
    end
    return s
end
