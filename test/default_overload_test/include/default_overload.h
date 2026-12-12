#ifndef DEFAULT_OVERLOAD_H
#define DEFAULT_OVERLOAD_H

/* Library-free fixture for calls that leave arguments out where the header
   has NO default, and another overload takes the shorter call through an
   implicit conversion (2026-12-11, from the Hub's Imath and tinygltf). The
   build makes one function per shorter call and keeps it only when the
   compiler shows the call is the member it is for
   (Compiler._row_selects_its_member). Beside them, members that really have
   defaults keep their shorter calls. Every function returns a number that
   says which C++ function ran and with what. Built with -fstandalone-debug. */

#include <string>

namespace dov {

/* Imath's half: a tag constructor with no default beside a constructor from
   float. H(Bits) compiles, as H(float): an unscoped enum converts to float. */
struct H {
    enum Tag { Bits = 0 };
    unsigned short v;
    H(float f) : v(static_cast<unsigned short>(999 + f)) {}
    H(Tag, unsigned short bits) : v(bits) {}
};
unsigned short h_value(const H *h);

/* tinygltf's Value: no default for (const unsigned char*, n). Box(p) with
   such a pointer compiles, as Box(bool). Not plain data (a std::string), so
   the wrapper also makes one with new. */
struct Box {
    explicit Box(bool b) : kind(1), text(b ? "true" : "false") {}
    explicit Box(const char *s) : kind(2), text(s) {}
    explicit Box(const unsigned char *p, unsigned long n) : kind(3), text((const char *)p, n) {}
    int kind;
    std::string text;
};
int box_kind(const Box *b);

/* A record passed by value, by reference and by rvalue reference. */
struct Big {
    int a, b, c, d;
};

class Calc {
public:
    enum Kind { KA = 0, KB = 1 };

    /* Two constructors share the prefix (int). Only the second has a
       default, and that default is itself a conversion (1 is an int). */
    Calc(int base, int extra);
    Calc(int base, double scale = 1);
    /* No default: Calc(k) is Calc(float). */
    Calc(float f);
    Calc(Kind k, int n);
    virtual ~Calc();

    /* Member functions: tag(k) is tag(float), add(a) is add(a, 7). */
    int tag(Kind k, int n);
    int tag(float f);
    int add(int a, int b = 7);
    int add(double d);

    /* Virtual: the row's own call names no function. */
    virtual int vtag(Kind k, int n);
    virtual int vtag(float f);
    virtual int vadd(int a, int b = 5);

    /* Static members. */
    static int stag(Kind k, int n);
    static int stag(float f);
    static int sadd(int a, int b = 3);

    /* A reference, an rvalue reference and a record by value before a default. */
    int refd(const Big &b, int k = 2) const;
    int rref(Big &&b, int k = 4);
    int byval(Big b, int k = 6);

    /* Two members share the prefix (int); sh(a) is the second one's. */
    int sh(int a, int b);
    int sh(int a, double c = 2.5);

    int base() const;
    double scale() const;

private:
    int m_base;
    double m_scale;
};

}

#endif
