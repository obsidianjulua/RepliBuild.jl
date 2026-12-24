#include "oh/front.h"
#include "oh/pool-inl.h"
namespace oh {
sink::~sink() {}
int feed(sink& s, int v) { return s.put(v); }
int metered(const meter& m) { return m.read(policy::block); }
}  // namespace oh
