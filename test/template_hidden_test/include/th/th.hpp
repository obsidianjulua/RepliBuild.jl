// Class templates whose members only a [types] templates entry instantiates,
// in a library built with -fvisibility=hidden (test_template_members_hidden_live.jl).
#pragma once

namespace th {

// Called by Acc<T>::twice. The templates unit instantiates it implicitly, as
// an inline function (linkonce_odr), never explicitly: it stays the library's
// own and out of the dynamic table.
template <class T> T add_self(T x) { return x + x; }

// The library's source names Acc<double> as a type and calls none of its
// members.
template <class T> struct Acc {
    T v;
    Acc(T x) : v(x) {}
    T get() const { return v; }
    T twice() const { return add_self(v); }
    T scaled(T k) const { return v * k; }
};

// No source of the library names Box<double>: only the templates unit does,
// so the DWARF declares it there and in no header. Its constructor and
// clamp() take default arguments; its destructor makes it no plain data, so
// it is made with `new` and owned by its Managed type.
template <class T> struct Box {
    T lo, hi;
    Box(T l, T h = T(10)) : lo(l), hi(h) {}
    ~Box() {}
    T width() const { return hi - lo; }
    T clamp(T x, T margin = T(0)) const {
        return x < lo + margin ? lo + margin : (x > hi - margin ? hi - margin : x);
    }
};

}  // namespace th
