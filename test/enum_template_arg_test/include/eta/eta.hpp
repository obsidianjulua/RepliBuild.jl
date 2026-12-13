// Class templates specialised on a value that is not a plain `int`: an
// enumerator, a scoped enumerator, a `short`, a `bool`, an `unsigned`. The
// demangler writes the first three as casts (`Paint<(eta::Color)1>`,
// `Gear<(eta::Mode)-3>`, `Notch<(short)-16382>`), the last two as literals
// (`Flag<true>`, `Count<7u>`). Every constructor and member is written in the
// class, so nothing defines it until the build does: the recipe lists the
// specialisations in [types] records (the forced unit defines their
// constructors) or in [types] templates (explicit instantiation defines every
// member). test_enum_template_args_live.jl.
#pragma once

namespace eta {

enum Color { red, green, blue };
enum class Mode : short { slow = -3, fast = 2 };

int version();

template <Color C> struct Paint {
    int v;
    Paint() : v(10 + int(C)) {}
    Paint(int k) : v(k * 100 + int(C)) {}
    int get() const { return v; }
    int plus(int d) const { return v + d; }
};

// Not plain data (a destructor of its own): made with `new`, owned by Julia.
template <Mode M> struct Gear {
    int v;
    Gear() : v(1000 + int(M)) {}
    Gear(int k, int scale = 2) : v(k * scale + int(M)) {}
    ~Gear() { v = 0; }
    int get() const { return v; }
};

template <short S> struct Notch {
    int v;
    Notch() : v(S) {}
    Notch(int k) : v(k + S) {}
    int get() const { return v; }
};

template <bool B> struct Flag {
    int v;
    Flag() : v(B ? 41 : 40) {}
    int get() const { return v; }
};

template <unsigned U> struct Count {
    unsigned v;
    Count() : v(U * 3u) {}
    unsigned get() const { return v; }
};

// A cast-spelled argument inside another template argument.
template <class T, Color C> struct Holder {
    T t;
    int c;
    Holder() : t(), c(int(C)) {}
    int get() const { return t.get() * 10 + c; }
};

}  // namespace eta
