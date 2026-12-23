#include "lookalike.hpp"

namespace lk {
basic_ostream<char>& shared() { static basic_ostream<char> s; return s; }
int put_to(basic_ostream<char>& os, int n) { for (int i = 0; i < n; ++i) os.put('x'); return os.written; }
}

namespace so {
int print_one(std::ostream& os, int x) { os << "one " << x; return x; }
int print_nothrow(std::ostream& os, int x) noexcept { os << "nothrow " << x; return x; }
std::ostream& chain(std::ostream& os) { return os << "chain"; }
int length(const std::string& s) { return static_cast<int>(s.size()); }
}

extern "C" int so_c_print(std::ostream& os, int x) { os << "c " << x; return x; }
