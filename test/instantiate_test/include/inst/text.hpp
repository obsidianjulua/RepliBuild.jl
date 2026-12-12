// Fixture for test_instantiate_live.jl: functions whose type names
// std::string. Under libstdc++ that type carries the ABI tag `cxx11`, and so
// does the constant the build's unit holds the function's address in. The
// library's own source does not include this header.
#pragma once
#include <cstddef>
#include <string>

namespace inst {

// std::string only as a parameter.
inline std::size_t text_length(const std::string& s) { return s.size(); }

// A function template that returns one.
template <class T> std::string label(T x) { return "v" + std::to_string(x); }

// A member whose class has no virtual function: it must not be read as one.
struct Tag {
    int id;
    std::string text() const { return "tag" + std::to_string(id); }
};

}  // namespace inst
