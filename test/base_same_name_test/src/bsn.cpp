#include "bsn.hpp"
namespace bsn {
exception::exception(int id) : id_(id) {}
exception::~exception() = default;
const char* exception::what() const noexcept { return "bsn::exception"; }
int exception::id() const { return id_; }
int code_of(const exception& e) noexcept { return e.id(); }

base::base() : b_(7) {}
base::~base() = default;
derived::derived(int d) : d_(d) {}
derived::~derived() = default;
int base_value(const base* b) noexcept { return b ? b->b_ : -1; }
int derived_value(const derived* d) noexcept { return d ? d->d_ + 100 * d->b_ : -1; }
}  // namespace bsn
