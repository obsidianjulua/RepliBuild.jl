// Uses HO_API and does not include api.h, so it compiles only after a header
// that does (concurrencpp's errors.h), and it sorts before all of those. Its
// classes have a virtual destructor and are thrown.
#pragma once
#include <stdexcept>
namespace ho {
struct HO_API base_error : public std::runtime_error { using runtime_error::runtime_error; ~base_error() override; };
struct HO_API late_error : public base_error { using base_error::base_error; ~late_error() override { ++ended; } };
}
