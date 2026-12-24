// The second fixture of test_streams_live.jl: a class that only looks like a
// standard stream, beside functions that take the real one. Nothing here
// includes <sstream>, so what the build's own unit brings in is seen.
#pragma once
#include <ostream>
#include <string>

// A library's own class with the standard one's bare name, template arguments
// and all: the debug information spells both alike.
namespace lk {
template <class C, class T = std::char_traits<C>> class basic_ostream {
public:
    int written = 0;
    void put(C) { ++written; }
};
basic_ostream<char>& shared();
int put_to(basic_ostream<char>& os, int n);
}  // namespace lk

namespace so {
int print_one(std::ostream& os, int x);
int print_nothrow(std::ostream& os, int x) noexcept;
std::ostream& chain(std::ostream& os);
int length(const std::string& s);
}  // namespace so

// C linkage: the symbol carries no parameter list, and this library has two
// classes of the name the debug information gives.
extern "C" int so_c_print(std::ostream& os, int x);
