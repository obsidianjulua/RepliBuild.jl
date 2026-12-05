#include "people.hpp"

namespace ppl {

static Person g_first{7, "the first person, with a name longer than the short buffer", 1.5};
static Person g_shared{8, "short", 2.5};
static Tagged g_tagged{"shared label", Person{9, "inner", 0.5}, "a note that is longer than any short string buffer"};

Person make_person(int id, const char* name, double score) { return Person{id, name, score}; }
Tagged make_tagged(const char* label, int id, const char* name, const char* note) {
    return Tagged{label, Person{id, name, 0.0}, note};
}
Settings make_settings(const char* title, int level) {
    Settings s;
    s.title = title;
    s.wide = L"wide";
    s.linked = &g_first.name;
    s.tags[0] = "a";
    s.tags[1] = "b";
    s.level = level;
    return s;
}
std::pair<std::string, int> make_pair_of(const char* s, int n) { return {s, n}; }

const Person* first_person() { return &g_first; }
Person* shared_person() { return &g_shared; }
void rename(Person& p, const char* name) { p.name = name; }
int name_length(const Person& p) { return (int)p.name.size(); }
Tagged* shared_tagged() { return &g_tagged; }

}  // namespace ppl
