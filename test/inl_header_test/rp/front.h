// The header a user includes. It declares the enum pool.h uses, then includes
// pool.h: pool.h does not compile by itself (spdlog's details/thread_pool.h
// uses async_overflow_policy from async_logger.h). With RP_SELF_CONTAINED it
// does: the control.
#pragma once
#include <memory>
#include <string>
#ifdef RP_SELF_CONTAINED
#include "rp/policy.h"
#else
namespace rp { enum class policy { block, drop }; }
#endif
namespace rp {
class pool;
class front {
 public:
  explicit front(std::string name);
  int submit(int v, policy p);
  const std::string& name() const { return name_; }
 private:
  std::string name_;
  std::shared_ptr<pool> pool_;
};
std::string greet(const std::string& who);
std::shared_ptr<pool> make_pool(int n);
front make_front(std::string name);
}  // namespace rp
#include "rp/pool.h"
