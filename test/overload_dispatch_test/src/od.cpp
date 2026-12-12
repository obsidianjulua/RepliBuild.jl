#include "od.hpp"
namespace od {
Matcher::Matcher(const std::string& pattern) : label_("label"), pattern_(pattern) {}
Matcher::~Matcher() {}
int Matcher::match(const std::string& subject, unsigned long offset) const {
    std::string::size_type at = subject.find(pattern_, offset);
    return at == std::string::npos ? 99 : 100 + (int)at;
}
int Matcher::match(const std::string& subject, const std::string& pattern, int) {
    return subject == pattern ? 201 : 200;
}
Matcher* make_matcher(const char* pattern) { return new Matcher(pattern); }
void free_matcher(Matcher* m) { delete m; }

int Node::kind() const { return kind_; }
int size_of(const Node::Array& a) { return 100 + (int)a.size(); }
int size_of(const Node::Object& o) { return 200 + (int)o.size(); }
int count_of(const Node::Array& a) { return 300 + (int)a.size(); }
int count_of(const Node::Object& o) { return 400 + (int)o.size(); }
Node::Object make_object() { Node::Object o; o["a"] = Node(); o["b"] = Node(); return o; }
Node::Array make_array() { return Node::Array(3); }
}
