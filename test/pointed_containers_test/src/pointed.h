// Containers a library fills through a pointer the caller gives it. In `pc` nothing but
// the pointer names most of the types, as in re2's `FilteredRE2::Compile`.
#pragma once
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace pc {

struct Pt { double x, y; };

// Counts the ones alive, so that an object ended twice or never shows.
struct Tok {
    int id;
    explicit Tok(int i);
    Tok(const Tok& o);
    ~Tok();
};
int live_toks();

void words(std::vector<std::string>* out);
int count(const std::vector<std::string>* in);                // -1 for a null one
void squares(std::vector<int>* out, int n);
void tally(std::map<std::string, int>* out, const std::string& word);
void corners(std::vector<Pt>* out);
void toks(std::vector<Tok>* out, int n);

// The library keeps this one.
void keep(std::vector<int>* v);
int kept_sum();

// Named by a reference too: what it was.
void scale(std::vector<double>* v, double by);
double sum(const std::vector<double>& v);

// An optional is a value and no container: its bytes are the caller's to give.
bool digit(char c, std::optional<int>* out);

// A template of the library's that only has the name.
template <class T> struct vector { T only; };
int only(vector<int>* v);

}  // namespace pc
