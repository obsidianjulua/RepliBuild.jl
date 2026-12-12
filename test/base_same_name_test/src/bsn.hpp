// A class named like its base in another namespace (`bsn::exception :
// std::exception`: nlohmann::json's `detail::exception` has this shape), and a
// class whose base is in its own namespace, for the base conversion that
// stays. test_base_same_name_live.jl builds, wraps and calls it.
#pragma once
#include <exception>
namespace bsn {
class exception : public std::exception {
public:
    explicit exception(int id);
    ~exception() override;
    const char* what() const noexcept override;
    int id() const;
private:
    int id_;
};
int code_of(const exception& e) noexcept;

class base {
public:
    base();
    virtual ~base();
    int b_;
};
class derived : public base {
public:
    explicit derived(int d);
    ~derived() override;
    int d_;
};
// Reads the base subobject: called with a `Managedderived`, the pointer is
// the one the wrapper's conversion to `Ptr{base}` gives.
int base_value(const base* b) noexcept;
int derived_value(const derived* d) noexcept;
}  // namespace bsn
