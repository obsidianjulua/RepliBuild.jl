// A library that takes std::string only by reference and by pointer: no
// function of its own passes or returns one by value. Whether the build still
// records the type depends on what the C++ runtime's headers instantiate in
// this unit, so the wrapper builds a string for a `const std::string&` here on
// some hosts and refuses a Julia string on others. See
// test_string_param_refusal_live.jl.
#include <string>

int ref_len(const std::string &s) { return static_cast<int>(s.size()); }

// Two of them, and an integer between: the refusal names the one it is about.
int ref_two(const std::string &a, int k, const std::string &b)
{
    return static_cast<int>(a.size()) + 100 * k + 10000 * static_cast<int>(b.size());
}

// noexcept: a C++ function that cannot throw is a plain call, not a thunk.
int ref_len_quiet(const std::string &s) noexcept { return static_cast<int>(s.size()); }

int wide_len(const std::wstring &s) { return static_cast<int>(s.size()); }

// The address of a string: a pointer, and an out-parameter the library writes
// through. No wrapper builds a string for these.
int ptr_len(const std::string *s) { return s ? static_cast<int>(s->size()) : -1; }

void ref_fill(std::string &out, int n) { out.assign(static_cast<std::size_t>(n), 'f'); }

std::string *ref_owned()
{
    static std::string s("owned");
    return &s;
}

// Strings the library owns, to pass back by address.
const std::string *ref_made()
{
    static const std::string s("made by the library");
    return &s;
}

const std::wstring *wide_made()
{
    static const std::wstring s(L"wide");
    return &s;
}
