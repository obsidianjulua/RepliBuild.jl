// A library with nothing to call: everything in it is behind a feature test
// that is off here, as Abseil's source_location.cc is under C++17. What is
// left is the includes, whose declarations alone give it a few KB of debug
// info and no function.
#include <cstddef>
#include <cstdint>
#if defined(BLANK_HAS_FEATURE)
extern "C" int blank_feature() { return 1; }
#endif
