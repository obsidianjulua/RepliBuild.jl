#include "pointed.h"

namespace pc {

static int live = 0;
Tok::Tok(int i) : id(i) { ++live; }
Tok::Tok(const Tok& o) : id(o.id) { ++live; }
Tok::~Tok() { --live; }
int live_toks() { return live; }

void words(std::vector<std::string>* out) {
    out->push_back("alpha");
    out->push_back("a word that is longer than a short string's own buffer");
}
int count(const std::vector<std::string>* in) { return in ? (int)in->size() : -1; }
void squares(std::vector<int>* out, int n) {
    for (int i = 1; i <= n; ++i) out->push_back(i * i);
}
void tally(std::map<std::string, int>* out, const std::string& word) { ++(*out)[word]; }
void corners(std::vector<Pt>* out) {
    out->push_back({0.0, 1.5});
    out->push_back({2.0, 3.5});
}
void toks(std::vector<Tok>* out, int n) {
    for (int i = 1; i <= n; ++i) out->push_back(Tok(i));
}

static std::vector<int>* kept = nullptr;
void keep(std::vector<int>* v) { kept = v; }
int kept_sum() {
    int s = 0;
    for (int x : *kept) s += x;
    return s;
}

void scale(std::vector<double>* v, double by) {
    for (double& x : *v) x *= by;
}
double sum(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return s;
}

bool digit(char c, std::optional<int>* out) {
    if (c < '0' || c > '9') { out->reset(); return false; }
    *out = c - '0';
    return true;
}

int only(vector<int>* v) { return v ? v->only : -1; }

}  // namespace pc
