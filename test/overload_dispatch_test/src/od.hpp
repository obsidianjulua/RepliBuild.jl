// Fixture for test_overload_dispatch_live.jl: two shapes of overloads where
// Julia's dispatch could reach a C++ function other than the one C++ would.
// Every function returns a number that says which of them ran.
#pragma once
#include <deque>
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

// 2. Two overloads taking different containers (the shape of tinygltf::Value).
//    A Julia vector is the array and a dictionary the object; an untyped
//    pointer could be either.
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
// Two containers that are one Julia type, a vector of Node: no Julia value
// says which function it is for.
typedef std::deque<Node> Queue;
int tally(const Node::Array& a);      // 500 + size
int tally(const Queue& q);            // 600 + size

// 3. A `const char*` overload and a `std::string` overload at one position,
//    beside an enum overload, which types the `const char*` position strictly
//    (the shape of Json::Value's constructors): a Julia string goes to the
//    `std::string` one. Each function records which overload ran (`which()`,
//    or its return) and how many characters it was given (`size()`).
enum Kind { kEmpty = 0, kNamed = 1 };
class Table {
public:
    explicit Table(Kind k);                   // which() 1
    explicit Table(const char* name);         // which() 2, size() strlen
    explicit Table(const std::string& name);  // which() 3, size() name.size()
    ~Table();
    int which() const;
    int size() const;
    int put(Kind k);                // 10
    int put(const char* s);         // 20 + strlen
    int put(const std::string& s);  // 30 + size
private:
    int which_ = 0;
    int size_ = 0;
    std::string name_;
};
// The same two overloads with nothing else beside them: a Julia string
// reached the `std::string` one already.
class Label {
public:
    explicit Label(const char* s);          // which() 2
    explicit Label(const std::string& s);   // which() 3
    int which() const;
private:
    int which_ = 0;
};
// A function that keeps the `std::string` it is given, and says so by
// deleting the overload for a temporary.
class Keeper {
public:
    Keeper();
    int hold(Kind k);                       // 1
    int hold(const char* s);                // 2
    int hold(const std::string& s);         // 3; keeps s.data()
    int hold(const std::string&&) = delete;
    int held_size() const;                  // strlen of what it keeps
private:
    const char* kept_ = nullptr;
};
// Told apart by the second argument: with an integer a string goes to the
// `const char*` one, with a double to the `std::string` one.
int pick(Kind k, int n);                    // 100 + n
int pick(const char* s, int n);             // 200 + n
int pick(const std::string& s, double x);   // 300 + s.size()
}
