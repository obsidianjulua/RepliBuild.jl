// Fixture for test_exclude_inline_live.jl: `[wrap] exclude_symbols` naming
// members the library's own translation unit never defines, which only the
// build's forced unit would (tomlplusplus's `path::begin`, defined in the
// class body).
#pragma once
namespace ex {
class Bag {
public:
    Bag();
    int count() const;                                  // out of line: a symbol of the library
    int first() const { return a_; }                    // inline: excluded
    int last() const { return b_; }                     // inline: kept
    int scaled(int k = 2) const { return a_ * k; }      // inline, with a default: excluded
    int sum() const;
private:
    int a_, b_;
};

// Every constructor inline: excluded.
struct Pt {
    int x, y;
    Pt(int a, int b) : x(a), y(b) {}
};

int pt_sum(const Pt &p);
}  // namespace ex
