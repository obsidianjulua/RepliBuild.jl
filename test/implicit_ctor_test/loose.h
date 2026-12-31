// Compiles only where `Count` is declared first, which no other header does:
// the build cannot include it, and that costs no class of ic.h anything.
#pragma once

namespace ic {
class Loose {
    std::string s_ = "loose";
    Count n_ = 1;

public:
    int get() const;
};
}  // namespace ic
