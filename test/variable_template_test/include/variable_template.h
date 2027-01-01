// Fixture for test_variable_templates_live.jl. The debug information names
// every instance of a variable template by the bare name (`slot`), and each is
// a variable of its own under a symbol of its own.
#pragma once
#include <string>
#include <utility>

namespace vt {
struct A { int v; };
struct B { int v; };
struct C { int v; };
enum class Kind { Low, High };

template <class T> int slot = 0;                  // an instance per type
template <> int slot<C> = 33;                     // an explicit specialization
template <int N> int numbered = N * 10;           // a non-type argument
template <Kind K> int kinded = 7;                 // an enumerator
template <class T> T typed = T(1);                // the value's type follows the argument
template <class T> std::string text = "t";        // no Julia value type: the pointer alone

// A static data member template, of a class and of a class template's instance.
struct Plain {
    template <class U> static int held;
    static int one;
protected:
    template <class U> static int guarded;
public:
    static int touch();
};
template <class U> int Plain::held = 5;
template <> int Plain::held<B> = 66;
template <class U> int Plain::guarded = 9;
template <class T> struct Reg {
    static int hits;
    template <class U> static int seen;
};
template <class T> int Reg<T>::hits = 1;
template <class T> template <class U> int Reg<T>::seen = 2;

// Two instances of one Julia name, and one whose name a plain global has.
namespace in { struct T { int v; }; }
struct in_T { int v; };
template <class T> int clash = 0;
extern int mark_vt_A;
template <class T> int mark = 0;

template <class T> thread_local int per_thread = 8;
extern thread_local int plain_tls;
extern int plain;

void setup();
// What C++ reads, by the number of the variable.
double read(int which);
}
