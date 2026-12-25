#include <string_view>
#include <vector>
int sv_len(std::string_view s) { return (int)s.size(); }
int sv_len_ref(const std::string_view& s) { return (int)s.size(); }
std::string_view sv_tail(std::string_view s, int n) { return s.substr(s.size() - (size_t)n); }
std::string_view sv_literal() { return "literal"; }
char sv_at(std::string_view s, int i) { return s[(size_t)i]; }
const std::string_view& sv_kept() { static const std::string_view s = "kept"; return s; }
std::vector<std::string_view> svv_make() { return {"one", "three"}; }
int svv_total(const std::vector<std::string_view>& v) { int t = 0; for (auto& s : v) t += (int)s.size(); return t; }
