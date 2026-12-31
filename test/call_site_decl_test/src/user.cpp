// The unit that calls: its debug info has both classes as forward
// declarations, with a declaration of each member it calls.
#include "call_site.hpp"
namespace cs {
bool has_at(const std::string& s) { RE re("@"); return re == s; }
int box_both(int v) { Box b(v); return b.both(); }
}
