// Fixture for test_overload_dispatch_live.jl: overloads where Julia's
// dispatch could reach a C++ function other than the one C++ would.
// Every function returns a number that says which of them ran.
#pragma once
#include <string>
namespace od {

// A member function and a static member function of one name, the static one
// taking a `std::string` where the member takes its object (the shape of
// Poco::RegularExpression::match).
class Matcher {
public:
    explicit Matcher(const std::string& pattern);
    ~Matcher();
    // 100 + where the pattern is in `subject` at or after `offset`; 99 if it is not
    int match(const std::string& subject, unsigned long offset = 0) const;
    // 201 if `subject` equals `pattern`, 200 if not
    static int match(const std::string& subject, const std::string& pattern, int options = 0);
private:
    std::string label_;     // "label": what the static reads as `subject` if it is given the object
    std::string pattern_;
};
Matcher* make_matcher(const char* pattern);   // a typed pointer the library hands out
void free_matcher(Matcher* m);
}
