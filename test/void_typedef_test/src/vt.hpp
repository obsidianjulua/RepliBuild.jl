// Functions whose return type is spelled through a typedef of `void`: the
// SFINAE idiom (`enable_if<cond, void>::type`), `std::void_t`, an alias
// template, a typedef of a typedef, a `const`-qualified one. DWARF writes each
// as a DW_TAG_typedef with no DW_AT_type (test_void_typedef_live.jl).
#pragma once
#include <type_traits>

namespace vt {
typedef void nothing;
typedef nothing nothing2;
typedef const void cnothing;
template <class T> using alias_void = void;

template <class T>
inline typename std::enable_if<std::is_integral<T>::value, void>::type store(T* p, T x) { *p = x; }
// The control: the same idiom naming a type that is not void.
template <class T>
inline typename std::enable_if<std::is_integral<T>::value, T>::type twice(T x) { return 2 * x; }

nothing store_plain(int* p, int x);
nothing2 store_tt(int* p, int x);
const nothing store_cq(int* p, int x);
cnothing store_cv(int* p, int x);
alias_void<int> store_alias(int* p, int x);
std::void_t<int, long> store_voidt(int* p, int x);
int is_set(nothing* q);              // a pointer to a typedef of void is `void*`
nothing* pass_through(nothing* q);

struct Box {
    int v;
    std::enable_if<true, void>::type set(int x);
    nothing2 add(int x);
};
Box* box_new();
void box_delete(Box* b);
int box_value(const Box* b);
}
