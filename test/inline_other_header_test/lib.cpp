// The library's one translation unit, built at -O2: every inline member it
// uses is inlined, and no symbol is left for any of them.
#include "widget_impl.h"
#include "knob.h"
#include "inl_knob.h"
#include "dial_config.h"
#include "dial_impl.h"
#include "lamp_impl.h"
#include "gadget.h"

namespace ih {

namespace detail {
int& made_count() { static int n = 0; return n; }
int& ended_count() { static int n = 0; return n; }
}  // namespace detail

int made() { return detail::made_count(); }
int ended() { return detail::ended_count(); }

Widget make(int v) { Widget w(v); w.set(v + 1); return w; }
int cxx_make_get(int v) { return make(v).get(); }

int knob_turned(int start, int by) { Knob k(start); return k.turn(by); }
int dial_read(int v) { return Dial(v).read(); }
int lamp_glow(int w) { return Lamp(w).glow(); }
Gadget make_gadget(int v) { return Gadget(v); }

}  // namespace ih
