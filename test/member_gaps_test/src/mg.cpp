// The library's own source: two functions, and none of the headers' members,
// constructor templates or friends used.
#include "mg/byuse.hpp"
#include "mg/refq.hpp"

namespace mg {
int live_vals = 0;
__attribute__((visibility("default"))) int version() { return 4; }
__attribute__((visibility("default"))) int alive() { return live_vals; }
__attribute__((visibility("default"))) int parser_size(const Parser& p) { return int(sizeof(p)); }
}
