// A library that also takes std::string by value, so the build records the
// type's layout and its constructor where the C++ runtime declares one. See
// test_string_param_refusal_live.jl.
//
// No function here returns a string or a pointer to one: such a function's
// name carries libstdc++'s ABI tag and no tag under libc++ (refs.cpp).
#include <string>

int val_len(const std::string &s) { return static_cast<int>(s.size()); }

int val_len_v(std::string s) { return static_cast<int>(s.size()); }

const void *val_made()
{
    static const std::string s("made by the library");
    return &s;
}

// A wide string, by value too: its layout is recorded, and no host builds one
// from a Julia string.
int wval_len(const std::wstring &s) { return static_cast<int>(s.size()); }

int wval_len_v(std::wstring s) { return static_cast<int>(s.size()); }

const void *wval_made()
{
    static const std::wstring s(L"wide");
    return &s;
}
