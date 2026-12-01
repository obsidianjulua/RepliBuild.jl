// A library that also passes std::string by value, so the build records the
// type's layout and its constructor where the C++ runtime declares one. See
// test_string_param_refusal_live.jl.
#include <string>

int val_len(const std::string &s) { return static_cast<int>(s.size()); }

int val_len_v(std::string s) { return static_cast<int>(s.size()); }

std::string val_make(int n) { return std::string(static_cast<std::size_t>(n), 'x'); }

const std::string *val_made()
{
    static const std::string s("made by the library");
    return &s;
}

// A wide string, by value too: its layout is recorded, and no host builds one
// from a Julia string.
int wval_len(const std::wstring &s) { return static_cast<int>(s.size()); }

std::wstring wval_make(int n) { return std::wstring(static_cast<std::size_t>(n), L'w'); }

const std::wstring *wval_made()
{
    static const std::wstring s(L"wide");
    return &s;
}
