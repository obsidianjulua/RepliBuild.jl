#include "od.hpp"
#include <cstring>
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
int tally(const Node::Array& a) { return 500 + (int)a.size(); }
int tally(const Queue& q) { return 600 + (int)q.size(); }
Node::Object make_object() { Node::Object o; o["a"] = Node(); o["b"] = Node(); return o; }
Node::Array make_array() { return Node::Array(3); }

Table::Table(Kind) : which_(1) {}
Table::Table(const char* name) : which_(2), size_((int)std::strlen(name)), name_(name) {}
Table::Table(const std::string& name) : which_(3), size_((int)name.size()), name_(name) {}
Table::~Table() {}
int Table::which() const { return which_; }
int Table::size() const { return size_; }
int Table::put(Kind) { return 10; }
int Table::put(const char* s) { return 20 + (int)std::strlen(s); }
int Table::put(const std::string& s) { return 30 + (int)s.size(); }

Label::Label(const char*) : which_(2) {}
Label::Label(const std::string&) : which_(3) {}
int Label::which() const { return which_; }

Keeper::Keeper() {}
int Keeper::hold(Kind) { return 1; }
int Keeper::hold(const char* s) { kept_ = s; return 2; }
int Keeper::hold(const std::string& s) { kept_ = s.data(); return 3; }
int Keeper::held_size() const { return kept_ ? (int)std::strlen(kept_) : -1; }

int pick(Kind, int n) { return 100 + n; }
int pick(const char*, int n) { return 200 + n; }
int pick(const std::string& s, double) { return 300 + (int)s.size(); }
}
