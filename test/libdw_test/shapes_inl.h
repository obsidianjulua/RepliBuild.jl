// Vec's member, defined inline outside the class, in a header of its own.
#pragma once
namespace geo {
inline int Vec::norm1() const { return (int)x + (int)y; }
}
