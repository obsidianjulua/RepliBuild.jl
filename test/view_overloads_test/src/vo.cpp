#include "vo.hpp"
#include <cstring>
#include <utility>

namespace vo {

static int say(int f, size_t a, size_t b) { return f * 10000 + int(a) * 100 + int(b); }

int parse(std::string_view doc, std::string_view path) { return say(1, doc.size(), path.size()); }
int parse(std::string_view doc, std::string&& path) { std::string kept = std::move(path); return say(2, doc.size(), kept.size()); }
int at(std::string_view s, int n) { return say(3, s.size(), size_t(n)); }
int at(std::string_view s, double x) { return say(4, s.size(), size_t(x)); }
int ref(const std::string_view& s, int n) { return say(5, s.size(), size_t(n)); }
int ref(const std::string_view& s, double x) { return say(6, s.size(), size_t(x)); }
int pick(std::string_view s, int n) { return say(7, s.size(), size_t(n)); }
int pick(const char* s, double x) { return say(8, std::strlen(s), size_t(x)); }
int tell(std::string_view s, double x) { return say(9, s.size(), size_t(x)); }
int tell(const std::string& s, int n) { return say(10, s.size(), size_t(n)); }
int add(const char* s) { return say(11, std::strlen(s), 0); }
int add(std::string_view s) { return say(12, s.size(), 0); }
int add(Kind k) { return say(13, size_t(k), 0); }
int both(std::string_view a, std::string_view b) { return say(14, a.size(), b.size()); }
int both(const char* a, const char* b) { return say(15, std::strlen(a), std::strlen(b)); }
int over(std::string_view s, int n) { return say(16, s.size(), size_t(n)); }
int over(std::string_view s, double x) { return say(17, s.size(), size_t(x)); }
int over(const char* s, int n) { return say(18, std::strlen(s), size_t(n)); }
int Store::find(std::string_view key) const { return say(19, key.size(), 0); }
int Store::find(const char* key, int a, int b) { return say(20, std::strlen(key), size_t(a) + size_t(b)); }
int Store::get(std::string_view key) const { return say(21, key.size(), 0); }
int Store::get(const char* key) { return say(22, std::strlen(key), 0); }
Store* make_store() { return new Store(); }
void free_store(Store* s) { delete s; }

}
