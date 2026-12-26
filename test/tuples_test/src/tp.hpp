// Pairs and tuples of plain data where a Julia Pair or Tuple goes, and types that only
// look like one. Built, wrapped and called by test_tuples_live.jl.
#pragma once
#include <complex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tp {

enum class Mode : unsigned char { Off = 0, On = 7 };
struct Pt { int x; double y; };

// A library's own templates of the two names: a pair with one member more, and a tuple
// nothing says the elements of.
template <class A, class B> struct pair { A first; B second; A extra; };
template <class A, class B> struct tuple { A a; B b; };

typedef std::pair<int, double> ID;
typedef std::tuple<int, double, char> IDC;

struct Rec {
    int tag = 0;
    ID pr{3, 4.5};
    IDC tu{1, 2.5, 'c'};
    std::pair<short, char> only{5, 'x'};             // named by no function: no struct
    std::tuple<char, long long> alone{'y', 6};
    const ID fixed{8, 8.5};
    std::pair<std::string, int> named{"key", 5};     // C++ does not copy one as its bytes
    pair<short, short> look{1, 2, 3};
};

// By value, by every reference.
double pair_sum(ID p);
double pair_sum_quiet(ID p) noexcept;
double pair_sum_ref(const ID& p);
double pair_sum_move(ID&& p);
void pair_swap_in(ID& p, int by);
double tup_sum(IDC t);
double tup_sum_quiet(IDC t) noexcept;
double tup_sum_ref(const IDC& t);
double tup_sum_move(IDC&& t);
void tup_grow(IDC& t);
double both_grow(ID& p, IDC& t, bool fail);
ID pair_make(int a, double b);
IDC tup_make(int a, double b, char c);
const IDC& tup_kept();

// Only ever by reference: the debug information has no layout of it.
long long wide_sum(const std::pair<long long, short>& p);
void wide_set(std::tuple<short, long long, short>& t);

// What the elements may be.
double rich(std::tuple<Mode, bool, Pt, std::complex<double>, const int*, float> t);
int nested(const std::pair<std::pair<int, char>, short>& p);
std::pair<std::pair<int, char>, short> nested_make(int a, char b, short c);
int one(std::tuple<int> t);
extern "C" double tp_c_sum(std::pair<double, double> p);

// What is no pair or tuple of plain data.
int named_len(const std::pair<std::string, int>& p);
int refs(std::tuple<int&, int&> t);
int look_pair(const pair<short, short>& p);
int look_tuple(tuple<int, int> t);

// A tuple of two goes to several of these.
int over(ID p);
int over(std::pair<int, int> p);
int over(int n);
int near2(ID p);
int near2(std::tuple<int, double> t);
int near2(std::tuple<int, double, int> t);
int plain(ID p);
int plain(const Pt& p);

struct Box {
    ID held{0, 0.0};
    Box() {}
    explicit Box(ID p) : held(p) {}
    double set(const ID& p) { held = p; return held.first + held.second; }
    ID get() const { return held; }
};

std::vector<IDC> tup_list(int n);
double tup_list_sum(const std::vector<IDC>& v);

Rec* rec();
const char* rec_text(const Rec* r, const char* what);
Rec rec_plain();

}  // namespace tp
