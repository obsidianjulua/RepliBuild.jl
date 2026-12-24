// The header a user includes. It declares the enum pool.h uses and then
// includes pool.h, which does not compile by itself (spdlog's
// details/thread_pool.h, whose async_overflow_policy is in async_logger.h).
#pragma once
namespace oh {
enum class policy { block, drop };
struct sink {
  virtual ~sink();
  virtual int put(int v) { return v; }
};
int feed(sink& s, int v);
}  // namespace oh
#include "oh/pool.h"
