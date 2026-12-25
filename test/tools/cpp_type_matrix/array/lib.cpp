#include <array>
#include <vector>
std::array<int, 4> arr_make(int k) { return {k, k + 1, k + 2, k + 3}; }
int arr_sum(std::array<int, 4> a) { return a[0] + a[1] + a[2] + a[3]; }
int arr_sum_ref(const std::array<int, 4>& a) { return a[0] + a[1] + a[2] + a[3]; }
std::array<double, 3> arrd_make(double k) { return {k, 2 * k, 3 * k}; }
double arrd_sum(std::array<double, 3> a) { return a[0] + a[1] + a[2]; }
void arr_fill(std::array<int, 4>& a, int v) { a.fill(v); }
const std::array<double, 3>& arrd_kept() { static const std::array<double, 3> a = {1.5, 2.5, 3.5}; return a; }
double arrv_sum(const std::vector<std::array<double, 2>>& v) { double t = 0; for (auto& a : v) t += a[0] + a[1]; return t; }
std::vector<std::array<double, 2>> arrv_make(int n) { std::vector<std::array<double, 2>> v; for (int i = 0; i < n; i++) v.push_back({(double)i, i + 0.5}); return v; }
