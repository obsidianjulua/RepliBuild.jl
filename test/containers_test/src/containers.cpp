#include "containers.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace lib {

static std::string g_record;
std::string record() { return g_record; }

// One element as text.
static void put(std::ostream& o, int v) { o << v; }
static void put(std::ostream& o, long v) { o << v; }
static void put(std::ostream& o, long long v) { o << v; }
static void put(std::ostream& o, double v) { o << v; }
static void put(std::ostream& o, const std::string& v) { o << '"' << v << '"'; }
static void put(std::ostream& o, Color v) { o << 'c' << static_cast<int>(v); }
static void put(std::ostream& o, const Tag& v) { o << 't' << v.n() << (v.in_place() ? "" : "!moved"); }
static void put(std::ostream& o, std::monostate) { o << "none"; }
template <class T> static void put(std::ostream& o, const std::shared_ptr<T>& v) { v ? (o << v->x << '/' << v->y) : (o << "null"); }
template <class A, class B> static void put(std::ostream& o, const std::pair<A, B>& v);
template <class... A> static void put(std::ostream& o, const std::tuple<A...>& v);
template <class... A> static void put(std::ostream& o, const std::variant<A...>& v);
template <class C> static auto put(std::ostream& o, const C& c) -> decltype(c.begin(), c.end(), void());
template <class A, class B> static void put(std::ostream& o, const std::pair<A, B>& v) { put(o, v.first); o << ':'; put(o, v.second); }
template <class... A> static void put(std::ostream& o, const std::tuple<A...>& v) {
    o << '<';
    std::apply([&](const A&... a) { ((put(o, a), o << ';'), ...); }, v);
    o << '>';
}
template <class... A> static void put(std::ostream& o, const std::variant<A...>& v) {
    o << v.index() << '=';
    std::visit([&](const auto& a) { put(o, a); }, v);
}
template <class C> static auto put(std::ostream& o, const C& c) -> decltype(c.begin(), c.end(), void()) {
    o << '[';
    bool first = true;
    for (auto it = c.begin(); it != c.end(); ++it) { if (!first) o << ' '; first = false; put(o, *it); }
    o << ']';
}
template <class T> static int note(const char* what, const T& c) {
    std::ostringstream o;
    o << what << ' ';
    put(o, c);
    g_record = o.str();
    return static_cast<int>(std::distance(c.begin(), c.end()));
}
template <class T> static int note1(const char* what, const T& v) {
    std::ostringstream o;
    o << what << ' ';
    put(o, v);
    g_record = o.str();
    return 1;
}
template <class O> static int note_maybe(const char* what, const O& v) {
    if (v.has_value()) return note1(what, v.value());
    g_record = std::string(what) + " nothing";
    return 0;
}

bool IdSet::insert(int id) {
    if (std::find(ids_.begin(), ids_.end(), id) != ids_.end()) return false;
    ids_.push_back(id);
    return true;
}
NoEnd make_no_end(int n) { return NoEnd(n); }
Once make_once(int n) { return Once(n); }
Scene make_scene(const std::string& title) { return Scene(title); }
int scene_ids(const Scene& s) { return static_cast<int>(s.end() - s.begin()); }
std::stack<int> make_stack(int n) { std::stack<int> s; for (int i = 0; i < n; ++i) s.push(i); return s; }
int stack_top(const std::stack<int>& s) { return s.top(); }

static long g_live = 0;
Tag::Tag(int n) : n_(n), self_(this) { ++g_live; }
Tag::Tag(const Tag& o) : n_(o.n_), self_(this) {
    if (o.n_ == 13) throw std::runtime_error("thirteen is not copied");
    ++g_live;
}
Tag::Tag(Tag&& o) noexcept : n_(o.n_), self_(this) { ++g_live; }
Tag& Tag::operator=(const Tag& o) { n_ = o.n_; return *this; }
Tag::~Tag() { --g_live; self_ = nullptr; }
int Tag::n() const { return n_; }
bool Tag::in_place() const { return self_ == this; }
long live_tags() { return g_live; }
Tag make_tag(int n) { return Tag(n); }
int tag_n(const Tag& t) { return t.n(); }
bool tag_in_place(const Tag& t) { return t.in_place(); }

static const char* const kLong = "a name longer than a short string's own buffer";
std::map<std::string, int> make_ages() { return {{"ann", 31}, {"bob", 7}, {kLong, -1}}; }
const std::map<std::string, int>& kept_ages() { static const std::map<std::string, int> m = make_ages(); return m; }
int take_ages(const std::map<std::string, int>& m) { return note("ages", m); }
int take_ages_value(std::map<std::string, int> m) { m["extra"] = 1; return note("ages by value", m); }
int take_ages_rvalue(std::map<std::string, int>&& m) { std::map<std::string, int> mine = std::move(m); return note("ages moved", mine); }
void grow_ages(std::map<std::string, int>& m) { note("grow", m); m.erase("ann"); m["zed"] = 26; if (m.count("boom")) throw std::runtime_error("boom"); }
int quiet_ages(const std::map<std::string, int>& m) noexcept { return static_cast<int>(m.size()); }
std::unordered_map<int, std::string> make_names(int n) {
    std::unordered_map<int, std::string> m;
    for (int i = 0; i < n; ++i) m[i] = "n" + std::to_string(i);
    return m;
}
int take_names(const std::unordered_map<int, std::string>& m) { return note("names", std::map<int, std::string>(m.begin(), m.end())); }
std::map<Color, double> make_weights() { return {{Color::Green, 0.5}, {Color::Blue, 2.0}}; }
double take_weights(const std::map<Color, double>& m) { note("weights", m); double s = 0; for (auto& e : m) s += e.second; return s; }
std::map<std::string, std::vector<int>> make_scores() { return {{"a", {1, 2, 3}}, {"b", {}}}; }
int take_scores(const std::map<std::string, std::vector<int>>& m) { return note("scores", m); }
std::map<std::string, std::map<int, std::vector<std::string>>> make_deep() { return {{"x", {{1, {"p", kLong}}, {2, {}}}}, {"y", {}}}; }
int take_deep(const std::map<std::string, std::map<int, std::vector<std::string>>>& m) { return note("deep", m); }
std::multimap<int, std::string> make_multi() { return {{2, "second"}, {1, "first"}, {2, "again"}}; }
int take_multi(const std::multimap<int, std::string>& m) { return note("multi", m); }
void grow_multi(std::multimap<int, std::string>& m) { m.emplace(9, "nine"); m.emplace(9, "nine too"); }
long long sum_large(const std::map<int, long long>& m) { long long s = 0; for (auto& e : m) s += e.first * e.second; return s; }
std::map<int, long long> make_large(int n) { std::map<int, long long> m; for (int i = 0; i < n; ++i) m[i] = 3LL * i; return m; }
Table<std::string, int> make_table() { Table<std::string, int> t; t.insert({"one", 1}); t.insert({"two", 2}); return t; }
int take_table(const Table<std::string, int>& t) { return note("table", std::map<std::string, int>(t.begin(), t.end())); }

std::set<std::string> make_words() { return {"pear", "fig", kLong}; }
const std::set<std::string>& kept_words() { static const std::set<std::string> s = make_words(); return s; }
int take_words(const std::set<std::string>& s) { return note("words", s); }
void grow_words(std::set<std::string>& s) { s.insert("new"); s.erase("fig"); }
static std::string lower(std::string s) { for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s; }
bool NoCase::operator()(const std::string& a, const std::string& b) const { return lower(a) < lower(b); }
std::set<std::string, NoCase> make_titles() { return {"One", "one", "Two"}; }
int take_titles(const std::set<std::string, NoCase>& s) { return note("titles", s); }
std::unordered_set<int> make_bag(int n) { std::unordered_set<int> s; for (int i = 0; i < n; ++i) s.insert(i * i); return s; }
int take_bag(std::unordered_set<int> s) { return note("bag", std::set<int>(s.begin(), s.end())); }
std::multiset<int> make_counts() { return {3, 1, 3, 2}; }
int take_counts(const std::multiset<int>& s) { return note("counts", s); }
IdSet make_ids(int n) { IdSet s; for (int i = n; i > 0; --i) s.insert(i); return s; }
int take_ids(const IdSet& s) { return note("ids", std::set<int>(s.begin(), s.end())); }

std::deque<int> make_queue(int n) { std::deque<int> q; for (int i = 0; i < n; ++i) q.push_front(i); return q; }
int take_queue(const std::deque<int>& q) { return note("queue", q); }
void grow_queue(std::deque<int>& q) { q.push_front(100); q.push_back(200); }
std::list<std::string> make_lines() { return {"one", "", kLong}; }
int take_lines(const std::list<std::string>& l) { return note("lines", l); }
std::forward_list<double> make_chain() { return {1.5, 2.5, -3}; }
double take_chain(const std::forward_list<double>& l) { note("chain", l); double s = 0; for (double d : l) s += d; return s; }
std::vector<Color> make_colors() { return {Color::Blue, Color::Red, Color::Green}; }
int take_colors(const std::vector<Color>& v) { return note("colors", v); }
void turn_colors(std::vector<Color>& v) { std::reverse(v.begin(), v.end()); }
std::vector<std::pair<std::string, int>> make_pairs() { return {{"k", 1}, {kLong, 2}, {"k", 3}}; }
int take_pairs(const std::vector<std::pair<std::string, int>>& v) { return note("pairs", v); }
std::vector<std::tuple<int, std::string, double>> make_triples() { return {std::make_tuple(1, std::string("a"), 0.5), std::make_tuple(2, std::string(kLong), -1.0)}; }
int take_triples(const std::vector<std::tuple<int, std::string, double>>& v) { return note("triples", v); }
std::pair<int, double> lone_pair() { return {4, 0.25}; }

std::vector<Tag> make_tags(int n) { std::vector<Tag> v; v.reserve(n); for (int i = 0; i < n; ++i) v.emplace_back(i + 1); return v; }
const std::vector<Tag>& kept_tags() { static const std::vector<Tag> v = make_tags(2); return v; }
int take_tags(const std::vector<Tag>& v) { return note("tags", v); }
int take_tags_value(std::vector<Tag> v) { return note("tags by value", v); }
void grow_tags(std::vector<Tag>& v) { v.emplace_back(77); }
int throw_tags(const std::vector<Tag>& v) { note("throwing", v); throw std::runtime_error("no tags"); }
std::vector<Tag> throw_making(int n) { std::vector<Tag> v = make_tags(n); throw std::runtime_error("not made"); }
std::map<std::string, Tag> make_tag_map() { std::map<std::string, Tag> m; m.emplace("a", Tag(1)); m.emplace("b", Tag(2)); return m; }
int take_tag_map(const std::map<std::string, Tag>& m) { return note("tag map", m); }
std::vector<std::shared_ptr<Pt>> make_points(int n) { std::vector<std::shared_ptr<Pt>> v; for (int i = 0; i < n; ++i) v.push_back(std::make_shared<Pt>(Pt{i, i / 2.0})); return v; }
double take_points(const std::vector<std::shared_ptr<Pt>>& v) { note("points", v); double s = 0; for (auto& p : v) s += p ? p->y : 0; return s; }

std::optional<int> maybe_int(int n) { return n > 0 ? std::optional<int>(n) : std::nullopt; }
int take_maybe_int(std::optional<int> v) { return note_maybe("maybe int", v); }
int take_maybe_int_ref(const std::optional<int>& v) { return note_maybe("maybe int ref", v); }
std::optional<std::string> maybe_text(int n) { return n > 0 ? std::optional<std::string>(std::string(n, 'x')) : std::nullopt; }
int take_maybe_text(const std::optional<std::string>& v) { return note_maybe("maybe text", v); }
int take_maybe_text_value(std::optional<std::string> v) { return note_maybe("maybe text value", v); }
void set_maybe_text(std::optional<std::string>& v) { if (v) v.reset(); else v = "set"; }
std::optional<Tag> maybe_tag(int n) { if (n > 0) return Tag(n); return std::nullopt; }
int take_maybe_tag(const std::optional<Tag>& v) { return note_maybe("maybe tag", v); }
std::optional<std::vector<int>> maybe_list(int n) { if (n < 0) return std::nullopt; return std::vector<int>(n, 4); }
int take_maybe_list(const std::optional<std::vector<int>>& v) { return note_maybe("maybe list", v); }
Maybe<double> maybe_own(int n) { return n > 0 ? Maybe<double>(n / 2.0) : Maybe<double>(); }
double take_maybe_own(const Maybe<double>& v) { note_maybe("maybe own", v); return v.has_value() ? v.value() : -1; }
Any3 make_any(int which) { if (which == 0) return 42; if (which == 1) return std::string(kLong); return Tag(which); }
const Any3& kept_any() { static const Any3 v = std::string("kept"); return v; }
int take_any(const Any3& v) { note1("any", v); return static_cast<int>(v.index()); }
int take_any_value(Any3 v) { note1("any by value", v); return static_cast<int>(v.index()); }
Num make_num(int which) { return which ? Num(2.5) : Num(4); }
double take_num(Num v) { note1("num", v); return std::visit([](auto x) { return static_cast<double>(x); }, v); }
double take_num_ref(const Num& v) { return take_num(v); }
void set_num(Num& v) { v = v.index() == 0 ? Num(0.5) : Num(1); }
std::vector<std::variant<std::monostate, long, double, std::string>> make_cells() { return {std::monostate(), 5L, 2.5, std::string("s")}; }
int take_cells(const std::vector<std::variant<std::monostate, long, double, std::string>>& v) { return note("cells", v); }

int take_pair_list(std::initializer_list<std::pair<std::string, int>> l) { return note("pair list", l); }
int take_tuple_list(std::initializer_list<std::tuple<int, std::string>> l) { return note("tuple list", l); }

int pick(const std::map<std::string, int>& m) { note("pick map int", m); return 1; }
int pick(const std::map<std::string, double>& m) { note("pick map double", m); return 2; }
int pick(const std::set<int>& s) { note("pick set", s); return 3; }
int pick(const std::vector<int>& v) { note("pick vector", v); return 4; }
int pick(const std::deque<int>& v) { note("pick deque", v); return 5; }
int pick(const std::string& s) { note1("pick text", s); return 6; }
int pick(double d) { note1("pick double", d); return 7; }
int choose(const std::optional<int>& v) { note_maybe("choose optional", v); return 1; }
int choose(int v) { note1("choose int", v); return 2; }
int choose(const char* v) { note1("choose text", std::string(v)); return 3; }
int reads(const std::map<int, int>& m) { note("reads const", m); return 1; }
int reads(std::map<int, int>& m) { note("reads", m); m[0] = 0; return 2; }
int only(const std::deque<double>& d) { note("only deque", d); return 1; }
int only(const double* p) { note1("only pointer", *p); return 2; }

std::map<std::string, int> split(const std::vector<int>& v, std::set<int>& odd, std::deque<int>& even) {
    for (int i : v) { if (i % 2) odd.insert(i); else even.push_back(i); }
    return {{"even", static_cast<int>(even.size())}, {"odd", static_cast<int>(odd.size())}};
}
int print_ages(const std::map<std::string, int>& m, std::ostream& out) {
    for (auto& e : m) {
        out << e.first << '=' << e.second << '\n';
        if (e.first == "boom") throw std::runtime_error("boom");
    }
    return static_cast<int>(m.size());
}
int read_into(const std::deque<int>& skip, std::istream& in, std::set<int>& into, std::ostream& log) {
    int n = 0;
    for (int v; in >> v; ++n) {
        if (std::find(skip.begin(), skip.end(), v) != skip.end()) { log << "skipped " << v << '\n'; continue; }
        into.insert(v);
        if (v == 13) throw std::runtime_error("thirteen");
    }
    return n;
}
int feed(const std::deque<char>& bytes) { g_record = "feed deque " + std::string(bytes.begin(), bytes.end()); return 1; }
int feed(std::istream& in) { std::string s; std::getline(in, s); g_record = "feed stream " + s; return 2; }
int always_throws(const std::map<std::string, int>& m) { note("throws", m); throw std::out_of_range("not this one"); }

}  // namespace lib
