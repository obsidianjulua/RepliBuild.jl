#include "tp.hpp"
#include <cstring>
#include <sstream>

namespace tp {

double pair_sum(ID p) { return p.first + 10 * p.second; }
double pair_sum_quiet(ID p) noexcept { return p.first + 10 * p.second; }
double pair_sum_ref(const ID& p) { return p.first + 10 * p.second; }
double pair_sum_move(ID&& p) { return p.first + 10 * p.second; }
void pair_swap_in(ID& p, int by) { p.first += by; p.second *= 2; }
double tup_sum(IDC t) { return std::get<0>(t) + 10 * std::get<1>(t) + 100 * std::get<2>(t); }
double tup_sum_quiet(IDC t) noexcept { return tup_sum(t); }
double tup_sum_ref(const IDC& t) { return tup_sum(t); }
double tup_sum_move(IDC&& t) { return tup_sum(t); }
void tup_grow(IDC& t) { std::get<0>(t) += 1; std::get<1>(t) *= 2; std::get<2>(t) += 3; }
double both_grow(ID& p, IDC& t, bool fail) {
    p.first += 1;
    tup_grow(t);
    if (fail) throw std::runtime_error("after writing");
    return pair_sum(p) + tup_sum(t);
}
ID pair_make(int a, double b) { return {a, b}; }
IDC tup_make(int a, double b, char c) { return IDC{a, b, c}; }
const IDC& tup_kept() { static IDC t{4, 5.5, 6}; return t; }

long long wide_sum(const std::pair<long long, short>& p) { return p.first + p.second; }
void wide_set(std::tuple<short, long long, short>& t) { t = std::make_tuple(short(std::get<2>(t)), std::get<1>(t) + 1, short(std::get<0>(t))); }

double rich(std::tuple<Mode, bool, Pt, std::complex<double>, const int*, float> t) {
    return int(std::get<0>(t)) + 10 * std::get<1>(t) + 100 * (std::get<2>(t).x + std::get<2>(t).y) + 1000 * std::get<3>(t).imag() +
           10000 * (std::get<4>(t) ? *std::get<4>(t) : 0) + std::get<5>(t);
}
int nested(const std::pair<std::pair<int, char>, short>& p) { return p.first.first + 10 * p.first.second + 100 * p.second; }
std::pair<std::pair<int, char>, short> nested_make(int a, char b, short c) { return {{a, b}, c}; }
int one(std::tuple<int> t) { return std::get<0>(t); }
extern "C" double tp_c_sum(std::pair<double, double> p) { return p.first + 10 * p.second; }

int named_len(const std::pair<std::string, int>& p) { return int(p.first.size()) + p.second; }
int refs(std::tuple<int&, int&> t) { return std::get<0>(t) + std::get<1>(t); }
int look_pair(const pair<short, short>& p) { return p.first + p.second + p.extra; }
int look_tuple(tuple<int, int> t) { return t.a + t.b; }

int over(ID) { return 1; }
int over(std::pair<int, int>) { return 2; }
int over(int) { return 3; }
int near2(ID) { return 1; }
int near2(std::tuple<int, double>) { return 2; }
int near2(std::tuple<int, double, int>) { return 3; }
int plain(ID) { return 1; }
int plain(const Pt&) { return 2; }

std::vector<IDC> tup_list(int n) { std::vector<IDC> v; for (int i = 1; i <= n; ++i) v.push_back(IDC{i, i + 0.5, char(i)}); return v; }
double tup_list_sum(const std::vector<IDC>& v) { double s = 0; for (auto& t : v) s += tup_sum(t); return s; }

Rec* rec() { static Rec r; return &r; }
Rec rec_plain() { return Rec(); }
const char* rec_text(const Rec* r, const char* what) {
    std::ostringstream s;
    if (!std::strcmp(what, "pr")) s << r->pr.first << " " << r->pr.second;
    if (!std::strcmp(what, "tu")) s << std::get<0>(r->tu) << " " << std::get<1>(r->tu) << " " << int(std::get<2>(r->tu));
    if (!std::strcmp(what, "only")) s << r->only.first << " " << int(r->only.second);
    if (!std::strcmp(what, "alone")) s << int(std::get<0>(r->alone)) << " " << std::get<1>(r->alone);
    if (!std::strcmp(what, "fixed")) s << r->fixed.first << " " << r->fixed.second;
    if (!std::strcmp(what, "named")) s << r->named.first << " " << r->named.second;
    if (!std::strcmp(what, "look")) s << r->look.first << " " << r->look.second << " " << r->look.extra;
    static std::string kept;
    kept = s.str();
    return kept.c_str();
}

double use_box() { Box b; Box c(ID{1, 2.0}); return b.set(ID{1, 2.0}) + c.get().second; }

}  // namespace tp
