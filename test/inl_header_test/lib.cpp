#include "rp/front.h"
#include "rp/pool-inl.h"
namespace rp {
front::front(std::string n) : name_(std::move(n)), pool_(std::make_shared<pool>(4)) {}
int front::submit(int v, policy p) { return pool_->post(v, p); }
std::string greet(const std::string& who) { return "hi " + who; }
counter make_counter(int n) { counter c; c.n = n; return c; }
std::shared_ptr<pool> make_pool(int n) { return std::make_shared<pool>(n); }
front make_front(std::string name) { return front(std::move(name)); }
}  // namespace rp
