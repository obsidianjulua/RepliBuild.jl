#include <memory>
#include <vector>
#include "lib.hpp"
std::shared_ptr<SNode> sp_make(int v) { return std::make_shared<SNode>(SNode{v}); }
int sp_read(const std::shared_ptr<SNode>& p) { return p ? p->v : -1; }
int sp_take(std::shared_ptr<SNode> p) { return p ? p->v : -1; }
long sp_count(const std::shared_ptr<SNode>& p) { return p.use_count(); }
SNode* sp_raw(const std::shared_ptr<SNode>& p) { return p.get(); }
std::weak_ptr<SNode> wp_of(const std::shared_ptr<SNode>& p) { return p; }
int wp_alive(const std::weak_ptr<SNode>& w) { return w.expired() ? 0 : 1; }
int sn_value(const SNode* n) { return n->v; }
int sn_value_ref(const SNode& n) { return n.v; }
std::shared_ptr<SNode> sp_none() { return nullptr; }
int sps_sides(std::shared_ptr<SShape> s) { return s->sides(); }
int sps_sides_ref(const std::shared_ptr<SShape>& s) { return s->sides(); }
std::vector<std::shared_ptr<SNode>> spv_make(int n) { std::vector<std::shared_ptr<SNode>> v; for (int i = 0; i < n; i++) v.push_back(sp_make(i)); return v; }
int spv_total(const std::vector<std::shared_ptr<SNode>>& v) { int t = 0; for (auto& p : v) t += p->v; return t; }
