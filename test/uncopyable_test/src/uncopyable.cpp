#include "uncopyable.hpp"

namespace un {

static int g_live = 0;
int live() { return g_live; }
Thing::Thing(int v) : v(v) { ++g_live; }
Thing::~Thing() { --g_live; }

Things things_make(int n) {
    Things t;
    for (int i = 1; i <= n; ++i) t.emplace_back(new Thing(i));
    return t;
}
int things_sum(const Things& t) { int s = 0; for (auto& p : t) s += p ? p->v : 0; return s; }
int things_take(Things t) { return things_sum(t); }
void things_grow(Things& t, int v) { t.emplace_back(v ? new Thing(v) : nullptr); }
Things& things_shared() { static Things& t = *new Things(); return t; }
int thing_value(const Thing* t) { return t->v; }

std::list<Token> tokens_make(int n) { std::list<Token> l; for (int i = 1; i <= n; ++i) l.emplace_back(i); return l; }
int token_n(const Token& t) { return t.n; }
std::map<int, std::unique_ptr<Thing> > index_make(int n) {
    std::map<int, std::unique_ptr<Thing> > m;
    for (int i = 1; i <= n; ++i) m[i * 10].reset(new Thing(i));
    return m;
}
std::vector<Things> nested_make(int n, int m) { std::vector<Things> v; for (int i = 0; i < n; ++i) v.push_back(things_make(m)); return v; }
std::vector<std::pair<int, std::unique_ptr<Thing> > > pairs_make(int n) {
    std::vector<std::pair<int, std::unique_ptr<Thing> > > v;
    for (int i = 1; i <= n; ++i) v.emplace_back(i, std::unique_ptr<Thing>(new Thing(i)));
    return v;
}

Crew crew_make(int id, int n) { return Crew{id, things_make(n)}; }
int crew_size(const Crew& c) { return (int)c.members.size(); }
int crew_take(Crew c) { return c.id + things_sum(c.members); }
Pinned::~Pinned() {}
Pinned pinned_make(int n) { return Pinned{things_make(n), n}; }
int pinned_size(const Pinned& p) { return (int)p.members.size(); }

#define UN_BOX_MAKE(N) Box##N box##N##_make(int n) { return Box##N{things_make(n), N}; }
UN_BOX_MAKE(1) UN_BOX_MAKE(2) UN_BOX_MAKE(3) UN_BOX_MAKE(4) UN_BOX_MAKE(5) UN_BOX_MAKE(6)

std::vector<Once> onces_make(int n) { std::vector<Once> v(n); for (int i = 0; i < n; ++i) v[i].v = i + 1; return v; }
int onces_sum(const std::vector<Once>& o) { int s = 0; for (auto& x : o) s += x.v; return s; }

Job::Job() : id(7), many(things_make(2)), by_id(index_make(3)) {}
Job* job_global() { static Job& j = *new Job(); return &j; }

}  // namespace un
