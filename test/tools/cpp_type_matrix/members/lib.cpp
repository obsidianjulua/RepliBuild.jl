#include "lib.hpp"
#include <sstream>
Record rec_make() {
    Record r;
    r.plain = 7; r.level = Level::High; r.raw[1] = 2.5;
    r.name = "a name longer than the short buffer"; r.view = "viewed";
    r.numbers = {1, 2, 3}; r.tags = {"x", "yy"}; r.parts = {{1, 0.5}, {2, 1.5}};
    r.attrs = {{"one", 1}, {"two", 2}}; r.ids = {4, 6}; r.queue = {8, 9};
    r.note = "noted"; r.choice = std::string("text"); r.dims = {1, 2, 3}; r.z = {1.0, -2.0};
    r.pr = {3, 4.5}; r.spr = {"key", 5}; r.tup = {6, "six"}; r.bits = {true, false, true};
    r.wide = L"wide"; r.fn = [](int x) { return x + 1; };
    r.shared = std::make_shared<Part>(Part{21, 2.1}); r.inner = {"inside", 12};
    return r;
}
static Record g_rec = rec_make();
Record* rec_global() { return &g_rec; }
// What the library reads in a member, as text: the check of a write.
std::string rec_text(const Record& r, const std::string& m) {
    std::ostringstream o;
    if (m == "plain") o << r.plain;
    else if (m == "level") o << (int)r.level;
    else if (m == "raw") o << r.raw[0] << ' ' << r.raw[1] << ' ' << r.raw[2];
    else if (m == "name") o << r.name;
    else if (m == "view") o << r.view;
    else if (m == "numbers") for (int x : r.numbers) o << x << ' ';
    else if (m == "tags") for (auto& x : r.tags) o << x << ' ';
    else if (m == "parts") for (auto& x : r.parts) o << x.id << ':' << x.weight << ' ';
    else if (m == "attrs") for (auto& x : r.attrs) o << x.first << ':' << x.second << ' ';
    else if (m == "ids") for (int x : r.ids) o << x << ' ';
    else if (m == "queue") for (int x : r.queue) o << x << ' ';
    else if (m == "note") o << (r.note ? *r.note : "(none)");
    else if (m == "choice") { if (r.choice.index() == 0) o << std::get<int>(r.choice); else o << '"' << std::get<std::string>(r.choice) << '"'; }
    else if (m == "dims") o << r.dims[0] << ' ' << r.dims[1] << ' ' << r.dims[2];
    else if (m == "z") o << r.z.real() << ' ' << r.z.imag();
    else if (m == "pr") o << r.pr.first << ' ' << r.pr.second;
    else if (m == "spr") o << r.spr.first << ' ' << r.spr.second;
    else if (m == "tup") o << std::get<0>(r.tup) << ' ' << std::get<1>(r.tup);
    else if (m == "bits") for (bool b : r.bits) o << (b ? '1' : '0');
    else if (m == "wide") o << r.wide.size();
    else if (m == "fn") o << r.fn(1);
    else if (m == "shared") o << r.shared->id;
    else if (m == "inner.text") o << r.inner.text;
    else o << "no such member";
    return o.str();
}
Job::Job(Part& p) : owned(new Part{31, 3.1}), chosen(p) { for (int i = 1; i < 3; i++) many.emplace_back(new Part{i, 0.5}); }
static Part g_part{41, 4.1};
Job* job_global() { static Job j(g_part); return &j; }
int job_count(const Job& j) { return j.count.load(); }
int part_id(const Part& p) { return p.id; }
int mx_try(std::mutex& m) { if (!m.try_lock()) return 0; m.unlock(); return 1; }
void str_add(std::string& s, const char* t) { s += t; }
int vec_len(const std::vector<int>& v) { return (int)v.size(); }
