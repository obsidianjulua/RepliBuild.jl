#include <initializer_list>
#include <complex>
#include <string>
#include <utility>
#include "lib.hpp"
int il_sum(std::initializer_list<int> l) { int t = 0; for (int x : l) t += x; return t; }
double il_sumd(std::initializer_list<double> l) { double t = 0; for (double x : l) t += x; return t; }
int il_count(const std::initializer_list<int>& l) { return (int)l.size(); }
int il_chars(std::initializer_list<std::string> l) { int t = 0; for (auto& s : l) t += (int)s.size(); return t; }
int il_nested(std::initializer_list<std::initializer_list<int>> l) { int t = 0, row = 1; for (auto& r : l) { for (int x : r) t += row * x; row++; } return t; }
int il_pairs(std::initializer_list<std::pair<const std::string, int>> l) { int t = 0; for (auto& p : l) t += (int)p.first.size() * p.second; return t; }
std::shared_ptr<IBox> il_box(int v) { return std::make_shared<IBox>(IBox{v}); }
int il_boxes(std::initializer_list<std::shared_ptr<IBox>> l) { int t = 0; for (auto& b : l) t += b->v; return t; }
double il_complex(std::initializer_list<std::complex<double>> l) { double t = 0; for (auto& z : l) t += z.real() + z.imag(); return t; }
Bag::Bag(std::initializer_list<int> l) : v_(l) {}
int Bag::total() const { int t = 0; for (int x : v_) t += x; return t; }
