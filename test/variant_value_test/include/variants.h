// Standard types whose bytes are described through bases, unions and empty
// records, crossing by value. Each `take_` answers which alternative arrived and
// what it held, in numbers no wrong register gives by accident.
#pragma once
#include <chrono>
#include <optional>
#include <span>
#include <variant>
#if __has_include(<expected>)
#include <expected>
#endif

namespace vv {

struct Point { double x, y; };
struct Dot { float x, y; };
enum class Mode : unsigned char { off = 3, on = 9 };

using ID  = std::variant<int, double>;
using FD  = std::variant<float, double>;             // the value in SSE, the index in INTEGER
using IFC = std::variant<int, float, char>;          // one eightbyte
using BC  = std::variant<bool, char>;                // two bytes
using PI  = std::variant<Point, int>;                // 24 bytes, in memory
using DI  = std::variant<Dot, int>;                  // 12 bytes
using MI  = std::variant<std::monostate, int>;
using ME  = std::variant<Mode, long>;

ID  make_id(int which);
FD  make_fd(int which);
IFC make_ifc(int which);
BC  make_bc(int which);
PI  make_pi(int which);
DI  make_di(int which);
MI  make_mi(int which);
ME  make_me(int which);

double take_id(ID v);
double take_fd(FD v);
double take_ifc(IFC v);
double take_bc(BC v);
double take_pi(PI v);
double take_di(DI v);
double take_mi(MI v);
double take_me(ME v);

// The registers around it: two are asked for where one is left, so it is in memory.
double id_after_five(int a, int b, int c, int d, int e, ID v, int after);
double id_and_fd(ID a, double between, FD b, int last);
double id_twice(ID a, ID b) noexcept;
ID     id_pass(ID v) noexcept;

// A library record that holds one, and one that holds an empty standard record.
struct Cell { ID v; int tag; };
struct Marked { int x; std::monostate m; };
struct Meter {
    ID  last;
    ID  read() const noexcept;
    int set(ID v);
};
Cell   make_cell(int which, int tag);
double take_cell(Cell c);
Marked make_marked(int x);
int    take_marked(Marked m);

std::optional<ID> maybe_id(int which);

// A view of exactly as many elements: its extent is an empty member over the pointer.
int  sum3(std::span<const int, 3> s);
int  sum3_after(int a, std::span<const int, 3> s, int b);
void fill2(std::span<double, 2> s, double x);
std::span<const int, 3> table3();

// Other standard records.
long long                 seconds_of(std::chrono::seconds s);
std::chrono::milliseconds to_ms(std::chrono::seconds s);
std::pair<int, std::monostate> with_nothing(int x);
int                            take_nothing(std::pair<int, std::monostate> p);

#ifdef __cpp_lib_expected
std::expected<int, double> half_of(int x);
double                     take_expected(std::expected<int, double> e);
#endif

}  // namespace vv
