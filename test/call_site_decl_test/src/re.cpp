// The unit that defines both classes, each member declared with its access.
#include "call_site.hpp"
namespace cs {
RE::RE(const std::string& pattern) : pattern_(pattern) {}
RE::~RE() {}
bool RE::match(const std::string& s, unsigned long off) const { return s.find(pattern_, off) != std::string::npos; }
int RE::find(const std::string& s, unsigned long off) const { auto p = s.find(pattern_, off); return p == std::string::npos ? -1 : int(p); }
bool RE::match(const std::string& s, const std::string& pattern, int options) { return options == 0 && RE(pattern).match(s, 0); }
int RE::guarded(const std::string& s, unsigned long off) const { return int(s.size() + off); }
int RE::secret(const std::string& s, unsigned long off) const { return int(s.size() + off) + 1; }
Box::Box(int x) : v(x) {}
int Box::shown(int a, int b) const { return v * 100 + a * 10 + b; }
int Box::hidden(int a, int b) const { return v * 100 + a * 10 + b; }
}
