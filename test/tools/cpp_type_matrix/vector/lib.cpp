#include <vector>
#include <string>
#include "types.hpp"
std::vector<int> vec_make(int n) { std::vector<int> v; for (int i = 1; i <= n; i++) v.push_back(i); return v; }
int vec_sum_ref(const std::vector<int>& v) { int s = 0; for (int x : v) s += x; return s; }
int vec_sum_val(std::vector<int> v) { int s = 0; for (int x : v) s += x; return s; }
void vec_push(std::vector<int>& v, int x) { v.push_back(x); }
std::vector<double> vecd_make(int n) { return std::vector<double>((size_t)n, 0.5); }
double vecd_sum(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return s; }
std::vector<P2> vecp_make(int n) { std::vector<P2> v; for (int i = 0; i < n; i++) v.push_back(P2{i, 2 * i}); return v; }
int vecp_sum(const std::vector<P2>& v) { int s = 0; for (auto& p : v) s += p.x + p.y; return s; }
std::vector<std::string> vecs_make(int n) { return std::vector<std::string>((size_t)n, "ab"); }
int vecs_total(const std::vector<std::string>& v) { int s = 0; for (auto& x : v) s += (int)x.size(); return s; }
std::vector<std::vector<int>> vecv_make(int n) { return std::vector<std::vector<int>>((size_t)n, std::vector<int>{1, 2}); }
int vecv_total(const std::vector<std::vector<int>>& v) { int s = 0; for (auto& r : v) for (int x : r) s += x; return s; }
std::vector<bool> vecb_make(int n) { return std::vector<bool>((size_t)n, true); }
int vecb_count(const std::vector<bool>& v) { int s = 0; for (bool b : v) s += b; return s; }
const std::vector<int>& vec_kept() { static const std::vector<int> v = {3, 4, 5}; return v; }
std::vector<int>& vec_kept_writable() { static std::vector<int> v = {7}; return v; }
int vec_sum_moved(std::vector<int>&& v) { std::vector<int> mine(static_cast<std::vector<int>&&>(v)); int s = 0; for (int x : mine) s += x; return s; }
void vecs_fill(std::vector<std::string>& out, int n) { out.assign((size_t)n, "xy"); }
void vecv_fill(std::vector<std::vector<int>>& out, int n) { out.clear(); for (int i = 1; i <= n; i++) out.push_back(std::vector<int>((size_t)i, i)); }
static const std::vector<int>* g_vec = nullptr;
void vec_keep(const std::vector<int>& v) { g_vec = &v; }
int vec_kept_sum() { return vec_sum_ref(*g_vec); }
int vecb_take(std::vector<bool> v) { return vecb_count(v); }
std::vector<Hue> vece_make() { return {Hue::Green, Hue::Red}; }
int vece_sum(const std::vector<Hue>& v) { int s = 0; for (Hue h : v) s += (int)h; return s; }
static int g_toks = 0;
VTok::VTok(int x) : v(x) { g_toks++; }
VTok::VTok(const VTok& o) : v(o.v) { g_toks++; }
VTok::~VTok() { g_toks--; }
int VTok::value() const { return v; }
int vtok_live() { return g_toks; }
std::vector<VTok> vect_make(int n) { std::vector<VTok> v; for (int i = 0; i < n; i++) v.emplace_back(i + 1); return v; }
int vect_total(const std::vector<VTok>& v) { int s = 0; for (auto& t : v) s += t.v; return s; }
