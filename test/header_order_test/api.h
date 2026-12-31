// The macro and the counters every other header uses.
#pragma once
#define HO_API __attribute__((visibility("default")))
namespace ho {
extern int ended;        // objects ended through their own destructors
}
