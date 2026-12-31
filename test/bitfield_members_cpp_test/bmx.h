// Fixture of test_bitfield_members_live.jl, C++: a record with bitfields, its
// `bool` ones (one wider than a bit) and its members that are not bitfields.
#pragma once
#include <string>

enum class Kind : unsigned char { None, Leaf, Node };
struct Pos { int row, col; };
union Num { int i; double d; };
struct Tiny { unsigned lo : 3; bool hi : 1; };
struct Rec {
    unsigned short symbol;
    unsigned short ids[3];
    Kind kind;
    Pos at;
    double weight;
    const char *name;
    Num n;
    Tiny tiny;
    static int count;
    bool on : 1;
    unsigned depth : 5;
    bool wide : 8;                 // a bool of eight bits, across two bytes
};
Rec bmx_make();
void bmx_set_on(Rec &r, int v);    // r.on = r.wide = v
int bmx_on(const Rec &r);
int bmx_wide(const Rec &r);
int bmx_depth(const Rec &r);
int bmx_symbol(const Rec &r);
int bmx_ids(const Rec &r, int i);
int bmx_kind(const Rec &r);
int bmx_at(const Rec &r);
double bmx_weight(const Rec &r);
char bmx_name0(const Rec &r);
double bmx_num(const Rec &r);
int bmx_tiny(const Rec &r);

// A member C++ does not copy as its bytes: no setter for it.
struct Holder { std::string text; int plain; unsigned a : 3; };
int bmx_plain(const Holder &h);
void bmx_fill(Holder *h);
