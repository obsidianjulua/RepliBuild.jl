// An amalgamated library: one source that carries its own declarations (what
// an amalgamation script writes), beside a header with the same declarations
// for users (include/amal.h).
namespace amal {
class Counter {
public:
    Counter() : n_(0) {}
    explicit Counter(int start) : n_(start) {}
    int bump() { return ++n_; }               // nothing calls it
    int get() const { return n_; }            // nothing calls it
    int late(int by) const;                   // declared, defined below
private:
    int n_;
};
struct Shared {                               // the header's has another layout
    int a;
    int first() const { return a; }
};
class Kernel {                                // in no header at all
public:
    explicit Kernel(int k) : k_(k) {}
    int run() const { return k_ * 2; }
private:
    int k_;
};
int library_version();
int use(const Counter& c, const Shared& s, const Kernel& k);
}

namespace amal {
int Counter::late(int by) const { return n_ + by; }
int library_version() { Counter c(6); Shared s{1}; Kernel k(3); return c.bump() + use(c, s, k); }
int use(const Counter&, const Shared&, const Kernel&) { return 0; }
}
