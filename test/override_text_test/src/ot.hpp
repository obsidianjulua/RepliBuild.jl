// Text between C++ and the Julia functions it calls, beside a std::string by
// value (test_override_text_live.jl).
#pragma once
#include <functional>
#include <string>

namespace ot {

// A `const char*` given back to C++, which reads it now or keeps it.
class Named {
public:
    virtual ~Named();
    virtual const char* name() const = 0;
    virtual const char* label(int id) { return id < 0 ? nullptr : "own"; }
};
std::string greet(const Named& n);                 // "hello " and the name; "(null)" for none
bool same_address(const Named& n);                 // two calls of name() give one address
void keep_name(const Named& n);                    // the pointer, not the text
std::string kept_name();
std::string both_labels(Named& n, int a, int b);   // two results held at once
int race_labels(Named& n, int threads, int rounds);   // labels that did not read back as their number
std::string call_text(const std::function<const char*(int)>& f, int v);
void keep_text_function(std::function<const char*(int)> f);
std::string kept_function_labels(int a, int b);    // two results of the kept one, held at once
void drop_text_function();

}  // namespace ot
