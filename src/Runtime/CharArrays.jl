"""
    RepliBuild.CharArrays

The text in a C `char name[N]`. A wrapper gives such a member as the tuple of
its bytes, which is what `uint8_t bytes[N]` is too, so which one is text is
the caller's to say: [`text`](@ref).
"""
module CharArrays

"""
    RepliBuild.text(chars) -> String
    RepliBuild.text(chars, width) -> Vector{String}

The text in a `char[N]` member, up to its first NUL, or all of it when it has
none:

    RepliBuild.text(insn.mnemonic)      # "mov", from char mnemonic[32]
    RepliBuild.text(rec.names, 16)      # one per row, from char names[4][16]

`chars` is the member's value, a tuple of bytes. An array of arrays is one tuple
of all its rows, one after the other, so `width` is C's last dimension. The `String` is a copy, and
bytes that are not UTF-8 are kept as they are.
"""
function text(chars::Tuple{Vararg{Union{UInt8,Int8}}})::String
    nul = findfirst(iszero, chars)
    bytes = Vector{UInt8}(undef, nul === nothing ? length(chars) : nul - 1)
    for i in eachindex(bytes)
        bytes[i] = chars[i] % UInt8
    end
    return String(bytes)
end

function text(chars::Tuple{Vararg{Union{UInt8,Int8}}}, width::Integer)::Vector{String}
    (width > 0 && length(chars) % width == 0) ||
        throw(ArgumentError("$(length(chars)) characters are not rows of $width: give C's last dimension, 16 for `char names[4][16]`."))
    return String[text(ntuple(i -> chars[at + i], Int(width))) for at in 0:Int(width):length(chars)-1]
end

end # module CharArrays
