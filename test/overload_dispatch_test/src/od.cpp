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
}
