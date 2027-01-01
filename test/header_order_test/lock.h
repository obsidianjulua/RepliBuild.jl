// No constructor in the source, and the library makes no Lock.
#pragma once
#include "api.h"
#include <mutex>
namespace ho {
class HO_API Lock { std::mutex m_; bool held_ = false; public: ~Lock(); bool try_lock(); };
}
