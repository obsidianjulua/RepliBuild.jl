#include "exec.h"
#include "res.h"
#include "lock.h"
#define HO_STRAY int
#include "stray.h"
namespace ho {
int ended = 0;
Exec::Exec(const Exec& o) : n_(o.n_) {}
Exec::~Exec() {}
base_error::~base_error() {}
int Exec::width() const { return n_; }
Res::~Res() { ++ended; }
int Res::get() const { if (v_ < 0) throw late_error("too late"); return v_; }
Lock::~Lock() { ++ended; }
bool Lock::try_lock() { std::lock_guard<std::mutex> g(m_); bool r = !held_; held_ = true; return r; }
Stray::~Stray() {}
int Stray::get() const { return v_; }
HO_API int ended_so_far() { return ended; }
// By value: held by the ownership unit's functions, which need exec.h and
// res.h. The classes the library throws bring err.h to that unit.
HO_API Exec wider(const Exec& e) { return Exec(e.width() + 1); }
HO_API Res doubled(const Res& r) { return Res(2 * r.get()); }
// A late_error behind a pointer to its base: only its own destructor counts.
HO_API base_error* make_error() { return new late_error("made"); }
}
