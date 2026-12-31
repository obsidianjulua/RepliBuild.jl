#include "variable_template.h"

namespace vt {
int Plain::one = 77;
int Plain::touch() { return ++guarded<A>; }
int mark_vt_A = 500;
int plain = 3;
thread_local int plain_tls = 12;

void setup() {
    slot<A> = 11;
    slot<B> = 22;
    slot<std::pair<int, int>> = 44;
    slot<A *> = 47;
    numbered<1> = 101;
    numbered<2> = 102;
    numbered<-3> = 103;
    kinded<Kind::Low> = 70;
    kinded<Kind::High> = 71;
    typed<double> = 1.5;
    typed<long> = 9;
    text<A> = "text of A";
    text<B> = "text of B";
    Plain::held<A> = 65;
    Reg<A>::hits = 201;
    Reg<B>::hits = 202;
    Reg<A>::seen<B> = 203;
    Reg<A>::seen<C> = 204;
    clash<in::T> = 301;
    clash<in_T> = 302;
    mark<A> = 501;
    mark<B> = 502;
    per_thread<A> = 81;
    per_thread<B> = 82;
}

double read(int which) {
    switch (which) {
    case 0: return slot<A>;
    case 1: return slot<B>;
    case 2: return slot<C>;
    case 3: return slot<std::pair<int, int>>;
    case 4: return slot<A *>;
    case 5: return numbered<1>;
    case 6: return numbered<2>;
    case 7: return numbered<-3>;
    case 8: return kinded<Kind::Low>;
    case 9: return kinded<Kind::High>;
    case 10: return typed<double>;
    case 11: return double(typed<long>);
    case 12: return Plain::held<A>;
    case 13: return Plain::held<B>;
    case 14: return Reg<A>::seen<B>;
    case 15: return Reg<A>::seen<C>;
    case 16: return Reg<A>::hits;
    case 17: return Reg<B>::hits;
    case 18: return Plain::one;
    case 19: return plain;
    case 20: return mark<B>;
    case 21: return mark_vt_A;
    }
    return -1;
}
}
