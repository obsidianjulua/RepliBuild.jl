#ifndef GU_TABLE_H
#define GU_TABLE_H

#include <array>

namespace gu {

/* Constants and no function: the whole library (Abseil's
   log/internal/nullguard.cc, which its logging libraries link). */
extern const std::array<char, 7> kNullChars;
extern const int kAnswerTable[3];

}  // namespace gu

#endif
