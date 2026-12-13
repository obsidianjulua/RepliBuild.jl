#include "coro.hpp"
#include <stdexcept>
namespace mini {
lazy_int::~lazy_int() { if (h) h.destroy(); }
bool lazy_int::done() const { return h && h.done(); }
int lazy_int::get() {
    if (!h.done()) h.resume();
    if (h.promise().error) std::rethrow_exception(h.promise().error);
    return h.promise().value;
}
lazy_int doubled(int x) { co_return 2 * x; }
lazy_int failing(int x) { throw std::runtime_error("failing coroutine"); co_return x; }
}
