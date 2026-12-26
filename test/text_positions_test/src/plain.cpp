// Plain strings and a class: nothing that needs a unit with <filesystem> in it.
#include <string>
#include <vector>

void append(std::string& s, int n) { s += std::string((std::size_t)n, '.'); }
std::vector<std::string> pair_of(const std::string& a) { return {a, a}; }
