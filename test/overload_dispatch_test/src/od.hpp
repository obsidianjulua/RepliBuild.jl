// Fixture for test_overload_dispatch_live.jl: two shapes of overloads where
// Julia's dispatch could reach a C++ function other than the one C++ would.
// Every function returns a number that says which of them ran.
#pragma once
#include <map>
#include <string>
#include <vector>
namespace od {

// 1. A member function and a static member function of one name, the static
//    one taking a `std::string` where the member takes its object (the shape
//    of Poco::RegularExpression::match).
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

// 2. Two overloads taking containers Julia builds no value of (their element
//    is not plain data): one Julia signature (the shape of tinygltf::Value).
class Node {
public:
    typedef std::vector<Node> Array;
    typedef std::map<std::string, Node> Object;
    Node() = default;
    explicit Node(const Array& a) : kind_(1), array_(a) {}
    explicit Node(const Object& o) : kind_(2), object_(o) {}
    int kind() const;
private:
    int kind_ = 0;
    std::string text_;
    Array array_;
    Object object_;
};
int size_of(const Node::Array& a);    // 100 + size
int size_of(const Node::Object& o);   // 200 + size
// The same pair, with the map's overload given a name of its own in the
// project file ([wrap.rename]).
int count_of(const Node::Array& a);   // 300 + size
int count_of(const Node::Object& o);  // 400 + size
Node::Object make_object();           // two members
Node::Array make_array();             // three elements
}
