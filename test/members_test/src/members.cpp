#include "members.hpp"
#include <new>
#include <sstream>
#include <stdexcept>

namespace lib {

static long g_made = 0, g_ended = 0;
long made() { return g_made; }
long ended() { return g_ended; }
Part::Part(int id, const std::string& name) : number(id), label(name) { ++g_made; }
Part::Part(const Part& o) : number(o.number), label(o.label) {
    if (label == "boom") throw std::runtime_error("this part is not copied");
    ++g_made;
}
Part::Part(Part&& o) noexcept : number(o.number), label(static_cast<std::string&&>(o.label)) { ++g_made; }
Part& Part::operator=(const Part& o) { number = o.number; label = o.label; return *this; }
Part& Part::operator=(Part&& o) noexcept { number = o.number; label = static_cast<std::string&&>(o.label); return *this; }
Part::~Part() { ++g_ended; }
int Part::id() const { return number; }
std::string Part::name() const { return label; }
Part make_part(int id, const std::string& name) { return Part(id, name); }
int part_id(const Part& p) { return p.number; }
int part_number(const Part* p) { return p->number; }
void append_to(std::string& s, const char* more) { s += more; }
int text_length(const std::string& s) { return static_cast<int>(s.size()); }
int tick(std::atomic<int>& t) { return ++t; }
Assembly* the_assembly() {
    static Assembly* a = nullptr;
    if (!a) {
        a = static_cast<Assembly*>(::operator new(sizeof(Assembly)));
        new (a) Assembly{1, Part(31, "main"), {Part(32, "left"), Part(33, "right")}, a->spares[1], a->main, a->k,
                         "a title", {1, 2}, {0}, {{1, 2, 3}, {4, 5, 6}}, {'t', 'a', 'g', 0}, make_record()};
    }
    return a;
}

static int g_int = 11;
Record make_record() {
    Record r = empty_record();
    r.id = 7; r.weight = 2.5; r.on = true; r.mode = Mode::Auto;
    r.at = Vec3{1, 2, 3};
    r.grid[0] = 4; r.grid[1] = 5; r.grid[2] = 6;
    r.tag[0] = 'h'; r.tag[1] = 'i';
    r.raw[0] = 9; r.raw[3] = 1;
    r.where = &g_int;
    r.name = "a name longer than a short string's own buffer";
    r.numbers = {1, 2, 3};
    r.parts.emplace_back(1, "one");
    r.parts.emplace_back(2, "two");
    r.words = {"alpha", ""};
    r.attrs = {{"POSITION", 0}, {"NORMAL", 1}};
    r.weights = {{1, 0.5}, {2, 1.5}};
    r.ids = {3, 1, 2};
    r.chain = {5, 4};
    r.note = std::string("noted");
    r.level = 3;
    r.value = std::string("text");
    r.shared = std::make_shared<Part>(5, "shared");
    r.middle.k = 1;
    r.middle.inner.text = "deep";
    r.middle.inner.codes = {8, 9};
    r.middle.inner.depth = 3;
    r.middle.table = {{"a", {1}}, {"b", {}}};
    r.hook = [](int x) { return x + 1; };
    r.wide = L"wide";
    return r;
}
Record empty_record() {
    Record r{};
    return r;
}
template <class C> static void list(std::ostream& o, const C& c) {
    o << "[";
    bool first = true;
    for (const auto& e : c) { o << (first ? "" : " ") << e; first = false; }
    o << "]";
}
template <class M> static void pairs(std::ostream& o, const M& m) {
    o << "[";
    bool first = true;
    for (const auto& e : m) { o << (first ? "" : " ") << e.first << "=" << e.second; first = false; }
    o << "]";
}
std::string describe(const Record& r) {
    std::ostringstream o;
    o << "id=" << r.id << " weight=" << r.weight << " on=" << r.on << " mode=" << int(r.mode)
      << " at=" << r.at.x << "," << r.at.y << "," << r.at.z << " grid=" << r.grid[0] << "," << r.grid[1] << "," << r.grid[2]
      << " tag=" << r.tag << " raw=" << int(r.raw[0]) << "," << int(r.raw[3]) << " where=" << (r.where ? *r.where : -1)
      << " name=" << r.name << " numbers=";
    list(o, r.numbers);
    o << " parts=[";
    for (std::size_t i = 0; i < r.parts.size(); ++i) o << (i ? " " : "") << r.parts[i].number << ":" << r.parts[i].label;
    o << "] words=";
    list(o, r.words);
    o << " attrs=";
    pairs(o, r.attrs);
    o << " weights=";
    pairs(o, std::map<int, double>(r.weights.begin(), r.weights.end()));
    o << " ids=";
    list(o, r.ids);
    o << " chain=";
    list(o, r.chain);
    o << " note=" << (r.note ? *r.note : "-") << " level=" << (r.level ? *r.level : -1)
      << " value=" << (r.value.index() == 0 ? "int:" + std::to_string(std::get<0>(r.value)) : "str:" + std::get<1>(r.value))
      << " shared=" << (r.shared ? r.shared->number : -1) << " k=" << r.middle.k << " text=" << r.middle.inner.text << " codes=";
    list(o, r.middle.inner.codes);
    o << " depth=" << r.middle.inner.depth << " table=[";
    for (const auto& e : r.middle.table) { o << e.first; list(o, e.second); }
    o << "]";
    return o.str();
}
void change(Record& r) { r.name = "changed"; r.numbers.push_back(99); r.attrs["new"] = 5; r.id = -1; }

Special* the_special() { static Special s; static bool once = (static_cast<Record&>(s) = make_record(), s.extra = {0.5}, true); (void)once; return &s; }
std::string special_extra() { std::ostringstream o; list(o, the_special()->extra); return o.str(); }

void Gauge::store(double v) {
    std::lock_guard<std::mutex> l(m_);
    if (v > 100) throw std::out_of_range("the gauge ends at 100");
    v_ = v;
}
struct Impl { int secret = 42; };
Job::Job() : Job(0) {}
Job::Job(int n) : number(n), count(n), ready(false), mode(Mode::Off), current(nullptr), impl(new Impl) {}
Job::~Job() {}
Job* the_job() { static Job j(3); return &j; }
std::string describe_job(const Job& j) {
    std::ostringstream o;
    o << "count=" << j.count << " ready=" << j.ready << " mode=" << int(j.mode.load()) << " gauge=" << j.gauge.load() << " bag=";
    list(o, j.bag);
    o << " name=" << j.record.name << " numbers=";
    list(o, j.record.numbers);
    return o.str();
}
void give_job_a_part(Job& j) {
    j.owned.reset(new Part(21, "owned"));
    j.shared = std::make_shared<Part>(22, "shared");
    j.handle.~Handle<Part>();
    new (&j.handle) Handle<Part>(j.owned.get());
    j.current = j.owned.get();
    j.bag.push_back(1);
    j.bag.push_back(2);
}

static int g_target = 5;
Fixed* the_fixed() { static Fixed f{12, "a title", {1, 2}, g_target, &g_int, "c text", {3}}; return &f; }
int fixed_target() { return g_target; }
HoldsFixed* the_holds_fixed() { static HoldsFixed h{{1, 2}, 3, "s"}; return &h; }

Packed* the_packed() { static Packed p{'c', 77, "packed", {1, 2, 3}, {4, 5}, Mode::On}; return &p; }
std::string describe_packed() {
    const Packed& p = *the_packed();
    std::ostringstream o;
    int n = p.n; float y; __builtin_memcpy(&y, reinterpret_cast<const char*>(&p.v) + 4, 4);
    o << p.c << " " << n << " " << p.s << " " << y << " ";
    list(o, p.ns);
    o << " " << int(p.m);
    return o.str();
}
Bits* the_bits() { static Bits b{5, 17, 8, {1, 2}}; return &b; }
std::string describe_bits() {
    std::ostringstream o;
    o << the_bits()->low << " " << the_bits()->high << " " << the_bits()->n << " ";
    list(o, the_bits()->ns);
    return o.str();
}
Plain* the_plain() { static Plain p{1, {1, 2, 3}, Mode::On, "plain"}; return &p; }
std::string describe_plain() {
    const Plain& p = *the_plain();
    std::ostringstream o;
    o << p.a << " " << p.v.x << "," << p.v.y << "," << p.v.z << " " << int(p.m) << " " << p.name;
    return o.str();
}

Widget::Widget() : n(2), title("a widget"), sizes{{"w", 3}} {}
Widget::~Widget() {}
int Widget::size() const { return n; }
std::string describe_widget(const Widget* w) {
    std::ostringstream o;
    o << w->n << " " << w->title << " ";
    pairs(o, w->sizes);
    return o.str();
}

}  // namespace lib

lib::Widget* create_widget() { return new lib::Widget(); }
void destroy_widget(lib::Widget* w) { delete w; }
