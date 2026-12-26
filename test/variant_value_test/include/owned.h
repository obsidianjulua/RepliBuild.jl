// Variants beside each other that are plain data and that are not, in the
// language mode (C++17) where the union inside one that is not is plain itself
// in libstdc++ 14 and older. Its own project: test_variant_value_live.jl builds
// it, and test/tools/gen_variant_dwarf_fixture.jl takes the vendored DWARF from it.
#pragma once
#include <optional>
#include <utility>
#include <variant>

namespace vo {

extern int live;
struct Owner {
    int n;
    explicit Owner(int n) : n(n) { ++live; }
    Owner(const Owner& o) : n(o.n) { ++live; }
    Owner& operator=(const Owner& o) { n = o.n; return *this; }
    ~Owner() { --live; n = -1; }
};

using Own = std::variant<int, Owner>;
using Num = std::variant<int, double>;
struct HoldsOwn { Own v; int tag; };
struct HoldsNum { Num v; int tag; };

Own make_own(int which);
Num make_num(int which);
int own_n(Owner o);
int live_owners();

int    take_own(Own v);
int    take_own_ref(const Own& v);
double take_num(Num v);
int    take_opt_own(std::optional<Own> v);
double take_opt_num(std::optional<Num> v);
int    take_pair_own(std::pair<int, Own> v);
int    take_pair_num(std::pair<int, Num> v);
int    take_pair_both(std::pair<Num, Owner> v);
int    take_holds_own(HoldsOwn v);
int    take_holds_num(HoldsNum v);

}  // namespace vo
