// The counters of tow_named.hpp. No function here names Named<std::string>:
// the recipe's [types] templates instantiates it.
#include "tow_named.hpp"

namespace tow {
int g_made = 0;
int g_ended = 0;
int made() { return g_made; }
int ended() { return g_ended; }
int live() { return g_made - g_ended; }
}  // namespace tow
