#include "held.hpp"

#include <cctype>

namespace held {

static long g_parts = 0;
Part::Part() : id(0), where(this) { ++g_parts; }
Part::Part(int i) : id(i), scores{i, 2 * i, 3 * i}, where(this) { ++g_parts; }
Part::Part(const Part& o) : id(o.id), scores(o.scores), where(this) { ++g_parts; }
Part& Part::operator=(const Part& o) { id = o.id; scores = o.scores; return *this; }
Part::~Part() { --g_parts; where = nullptr; id = -1; }
bool Part::in_place() const { return where == this; }
long live_parts() noexcept { return g_parts; }
int id_of(const Part& p) { return p.in_place() ? p.id : -1000; }

bool NoCase::operator()(const std::string& a, const std::string& b) const {
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        int x = std::tolower(static_cast<unsigned char>(a[i])), y = std::tolower(static_cast<unsigned char>(b[i]));
        if (x != y) return x < y;
    }
    return a.size() < b.size();
}

Model::Model()
    : id(7), numbers{10, 20, 30, 40}, points{{1, 2}, {3, 4}}, modes{Mode::On, Mode::Auto}, rows{{1}, {2, 3}, {}, {4, 5, 6}},
      parts{Part(1), Part(2), Part(3)}, groups{{Part(4)}, {Part(5), Part(6)}},
      shared{std::make_shared<Part>(8), nullptr}, words{"alpha", "", "a word that is longer than a short string's own buffer"},
      ids{5, 1, 3}, attrs{{"POSITION", 0}, {"NORMAL", 1}}, tables{{"a", {1, 2}}, {"b", {3}}}, weights{{1, 0.5}, {2, 1.5}},
      notes{{1, "one"}, {1, "uno"}, {2, "two"}}, chain{{1, 2}, {3}}, queue{0.5, 1.5}, level(3), fixed{7, 8} {
    by_id.emplace(9, Part(9));
    bag.push_back(100);
    bag.push_back(200);
}
std::vector<int>& Model::numbers_ref() { return numbers; }
const std::vector<int>& Model::numbers_const() const { return numbers; }
std::vector<int>* Model::numbers_at() { return &numbers; }
const std::map<std::string, int>& Model::attrs_const() const noexcept { return attrs; }
std::list<std::vector<int> >& Model::chain_ref() { return chain; }
Model& the_model() { static Model m; return m; }
Model make_model() { return Model(); }

std::vector<int> iota(int n) { std::vector<int> v; for (int i = 1; i <= n; ++i) v.push_back(i); return v; }
std::vector<Part> parts(int n) { std::vector<Part> v; for (int i = 1; i <= n; ++i) v.push_back(Part(i)); return v; }
std::set<std::string> names() { return {"ann", "bob"}; }
std::map<std::string, int> ages() { return {{"ann", 31}, {"bob", 7}}; }
std::set<std::string, NoCase> loose() { return {"Ann", "BOB"}; }
Bag bag_of(int n) { Bag b; for (int i = 1; i <= n; ++i) b.push_back(i); return b; }
Sealed sealed_of(int n) { Sealed b; for (int i = 1; i <= n; ++i) b.push_back(i); return b; }
Split split_of(int n) { Split b; for (int i = 1; i <= n; ++i) b.push_back(i); return b; }

void grow(std::vector<int>& v, int n) {
    for (int i = 0; i < n; ++i) v.push_back(1000 + i);
}
void shrink(std::vector<int>& v, int n) { v.resize(static_cast<std::size_t>(n)); v.shrink_to_fit(); }
void drop_row(Model& m) { m.rows.pop_back(); m.rows.shrink_to_fit(); }
void erase_table(Model& m, const std::string& key) { m.tables.erase(key); }
void pop_chain(Model& m) { m.chain.pop_front(); }

long sum(const std::vector<int>& v) { long s = 0; for (int x : v) s += x; return s; }
long sum_value(std::vector<int> v) { long s = sum(v); v.clear(); return s; }
long sum_at(const std::vector<int>* v) { return v ? sum(*v) : -1; }
void append(std::vector<int>& v, int x) { v.push_back(x); }
std::size_t bump(std::map<std::string, int>& m) { for (auto& e : m) ++e.second; m["new"] = 0; return m.size(); }
long bag_sum(const Bag& b) { long s = 0; for (int x : b) s += x; return s; }
long bag_value(Bag b) { b.push_back(1000); return bag_sum(b); }
void bag_add(Bag& b, int x) { b.push_back(x); }
long part_ids(const std::vector<Part>& v) { long s = 0; for (const Part& p : v) s = 10 * s + id_of(p); return s; }
long group_ids(const std::vector<std::vector<Part> >& v) { long s = 0; for (const auto& g : v) s = 1000 * s + part_ids(g); return s; }
int which(const std::vector<int>& v) { return 100 + static_cast<int>(v.size()); }
int which(const std::vector<double>& v) { return 200 + static_cast<int>(v.size()); }

static const std::vector<int>* g_kept = nullptr;
static std::map<std::string, int>* g_map = nullptr;
void keep(const std::vector<int>& v) { g_kept = &v; }
void keep_map(std::map<std::string, int>* m) { g_map = m; }
long kept_sum() {
    long s = g_kept ? sum(*g_kept) : 0;
    if (g_map) for (const auto& e : *g_map) s += e.second;
    return s;
}
void kept_append(int x) {
    if (g_kept) const_cast<std::vector<int>*>(g_kept)->push_back(x);
    if (g_map) (*g_map)["kept"] = x;
}
void forget() { g_kept = nullptr; g_map = nullptr; }

}  // namespace held
