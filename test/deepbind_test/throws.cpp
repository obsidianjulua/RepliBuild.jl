// What only a C++ library does: an exception that leaves it, text it returns, and
// an exception it catches itself by a base class.
#include <cmath>
#include <stdexcept>
#include <string>

namespace dm {
int refuse(int code) { throw std::out_of_range("refused " + std::to_string(code)); }
std::string shout(const std::string &s) { return s + "!"; }
bool caught() {
    try { refuse(3); } catch (const std::exception &) { return true; }
    return false;
}
double root(double x) {                       // through a thunk: it may throw
    if (x < 0) throw std::domain_error("negative");
    return std::pow(x, 0.3);
}
}
