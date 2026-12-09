// A library whose functions take and return `std::array` in every position:
// by value, by `const&`, by a reference written through, returned by value
// and by `const&`, as the element of a `std::vector` at one and two levels,
// nested, and of a scalar, an enum, a library struct and `bool`. Every
// function lets C++ say what it received (a sum, a count, a code), so a check
// never rests on Julia's reading alone.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sa {

enum class Color : std::uint8_t { Red = 1, Green = 2, Blue = 3 };

struct Pt {
    double x;
    double y;
};

// A library struct with a `std::array` member.
struct Tri {
    std::array<double, 3> w;
    int id;
};

// Named like the standard one, and no array of N elements: it keeps one more
// than it says. The compiler says so; the name cannot.
template <class T, unsigned N> struct array {
    T e[N];
    T extra;
    constexpr const T* data() const { return e; }
    constexpr std::size_t size() const { return N; }
};

// ── One std::array ──────────────────────────────────────────────────────────
double sum2(std::array<double, 2> a);                       // by value
long long isum4(const std::array<int, 4>& a);               // by const&, and nothing crosses it by value
void fill4(std::array<int, 4>& a, int v);                   // written through
std::array<double, 2> origin();                              // returned by value: {1.5, 2.5}
const std::array<double, 3>& basis(int i);                   // returned by const&: row i of the identity
long long bytes_sum(const std::array<std::uint8_t, 4>& b);  // a narrow element

// ── As the element of a std::vector ─────────────────────────────────────────
double vsum(const std::vector<std::array<double, 2> >& v);           // x + y over every point
std::size_t vcount(std::vector<std::array<double, 2> > v);           // by value
void vscale(std::vector<std::array<double, 2> >& v, double k);       // written: every coordinate times k, one point appended
std::vector<std::array<double, 2> > square(double s);                // (0,0) (s,0) (s,s) (0,s)
const std::vector<std::array<double, 2> >& kept();                   // returned by const&: three points

// Two levels: a polygon, its outline first and then its holes.
double rings_sum(const std::vector<std::vector<std::array<double, 2> > >& r);   // x + y over every point
std::size_t rings_points(const std::vector<std::vector<std::array<double, 2> > >& r);
void rings_push(std::vector<std::vector<std::array<double, 2> > >& r, double s); // a ring of one point (s, s) appended
std::vector<std::vector<std::array<double, 2> > > grid(int n);                  // n rings, ring i has i + 1 points (i, j)

// ── Nested ──────────────────────────────────────────────────────────────────
double trace3(const std::array<std::array<double, 3>, 3>& m);
std::array<std::array<double, 3>, 3> identity3();
double vtrace(const std::vector<std::array<std::array<double, 3>, 3> >& ms);   // the sum of the traces

// ── Elements of other kinds ─────────────────────────────────────────────────
int colors_code(const std::array<Color, 3>& c);                  // c[0] * 100 + c[1] * 10 + c[2]
int vcolors(const std::vector<std::array<Color, 2> >& v);         // sum of every code
double pts_sum(const std::array<Pt, 2>& p);                      // x + y of both
double vpts(const std::vector<std::array<Pt, 2> >& v);            // x + y of every point
int bools(const std::array<bool, 4>& b);                         // how many are true
int vbools(const std::vector<std::array<bool, 3> >& v);           // how many are true
std::vector<std::array<bool, 3> > bool_rows(int n);              // row i: (i odd, true, false)

// ── Two overloads a tuple of two reaches: told apart by the element type ────
int pick(const std::array<int, 2>& a);                           // 1
int pick(const std::array<double, 2>& a);                        // 2

// ── A member ────────────────────────────────────────────────────────────────
double tri_sum(const Tri& t);                                    // w[0] + w[1] + w[2] + id
Tri tri_make(double a);                                          // w = (a, 2a, 3a), id = 7

// ── The one that only looks like an array of N ──────────────────────────────
double lookalike(const std::vector<sa::array<double, 2> >& v);   // e[0] + e[1] + extra over every one

}  // namespace sa
