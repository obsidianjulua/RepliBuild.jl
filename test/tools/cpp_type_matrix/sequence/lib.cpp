#include <deque>
#include <list>
#include <bitset>
#include <forward_list>
#include <stack>
#include <string>
#include "lib.hpp"
std::deque<int> dq_make(int n) { std::deque<int> d; for (int i = 0; i < n; i++) d.push_back(i); return d; }
int dq_sum(const std::deque<int>& d) { int t = 0; for (int x : d) t += x; return t; }
std::list<int> list_make(int n) { std::list<int> l; for (int i = 0; i < n; i++) l.push_back(i); return l; }
int list_sum(const std::list<int>& l) { int t = 0; for (int x : l) t += x; return t; }
std::bitset<8> bits_make(int v) { return std::bitset<8>((unsigned long)v); }
int bits_count(std::bitset<8> b) { return (int)b.count(); }
// 1 when walking size() nodes from begin() arrives at end(). A list's end marker
// is inside the list object, so a list moved bytewise to another address fails
// this. Reads only the list's own nodes.
int list_intact(const std::list<int>& l) { auto it = l.begin(); for (size_t i = 0; i < l.size(); i++) ++it; return it == l.end() ? 1 : 0; }
// The same check on a value that never left C++: what the probe compares with.
int list_intact_self() { auto l = list_make(4); return list_intact(l); }
void dq_front(std::deque<int>& d, int v) { d.push_front(v); }
int dq_sum_val(std::deque<int> d) { d.push_back(100); return dq_sum(d) - 100; }
static const std::deque<int>* g_dq = nullptr;
void dq_keep(const std::deque<int>& d) { g_dq = &d; }
int dq_kept_sum() { return dq_sum(*g_dq); }
std::list<std::string> lists_make() { return {"one", "two"}; }
int lists_total(const std::list<std::string>& l) { int t = 0; for (auto& s : l) t += (int)s.size(); return t; }
std::forward_list<int> fl_make(int n) { std::forward_list<int> l; for (int i = n; i > 0; i--) l.push_front(i); return l; }
int fl_sum(const std::forward_list<int>& l) { int t = 0; for (int x : l) t += x; return t; }
std::stack<int> stk_make(int n) { std::stack<int> s; for (int i = 0; i < n; i++) s.push(i); return s; }
int stk_top(const std::stack<int>& s) { return s.top(); }
Ring ring_make(int n) { Ring r; for (int i = 0; i < n; i++) r.push_back(10 * i); return r; }
int ring_sum(const Ring& r) { int t = 0; for (int x : r) t += x; return t; }
