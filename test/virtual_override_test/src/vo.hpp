// Classes a library calls back through, one per shape the build's subclass has
// to answer (test_virtual_overrides_live.jl).
#pragma once
#include <memory>
#include <string>

namespace vo {

enum class Mode : unsigned char { off, on, automatic };
class Plain;
struct Data { int id; double weight; };

extern int alive;          // Tracked objects now

// An interface: pure virtual functions, everything inline, no constructor declared.
class Listener {
public:
    virtual ~Listener() {}
    virtual void onValue(int v) = 0;
    virtual int onData(const Data& d, Mode m) = 0;
    virtual std::string onText(const std::string& s) { return "base:" + s; }
    virtual int onQuiet(int v) noexcept { return v; }
};

int fire(Listener& l, int v);                     // onValue(v)
int ask(Listener* l, int id, double weight);      // onData
int ask_noexcept(Listener& l, int id) noexcept;   // onData, where nothing may be thrown
std::string text(Listener& l, const std::string& s);
int quiet(Listener& l, int v);
int fire_on_thread(Listener& l, int v);           // onValue on a thread of the library's, joined
void keep(Listener* l);                           // stored, not owned
int fire_kept(int v);
void start_worker(int rounds);                    // a thread that calls the stored one, not waited for
int stop_worker();                                // calls made
int swallow(Listener& l, int v);                  // catches whatever comes out: 1 when something did

// The library holds one through a smart pointer, and lets go of it here or on
// a thread of its own.
void keep_shared(std::shared_ptr<Listener> l);
void keep_shared_ref(const std::shared_ptr<Listener>& l);
void keep_unique(std::unique_ptr<Listener> l);
int fire_held(int v);                             // onValue(v) on each one held; how many
long held_count();                                // owners of the shared one
void drop_held();
void drop_held_on_thread();
extern int listeners;                             // Counted objects now
class Counted : public Listener {                 // counts its objects
public:
    Counted() { ++listeners; }
    ~Counted() override { --listeners; }
    void onValue(int) override {}
};
void keep_plain(std::shared_ptr<Plain> p);        // no virtual destructor: a shared_ptr's deleter knows
int plain_held();
void take_plain(std::unique_ptr<Plain> p);        // ...and a unique_ptr would not

// Every function has an implementation; const and overloaded ones.
class Tracked {
public:
    Tracked();
    virtual ~Tracked();
    virtual int weight() const;
    virtual int scale(int v);
    virtual double scale(double v);
    virtual int peek();
    virtual int peek() const;
    int total() const { return weight() * 100; }
};
int weigh(const Tracked& t);
int scale_int(Tracked& t, int v);
double scale_double(Tracked& t, double v);
int peek_both(Tracked& t);                        // peek() * 10 + peek() const
void own(Tracked* t);                             // the library deletes it, in drop_owned
void drop_owned();

// Constructor arguments, a default, and the template-method pattern: a
// protected constructor's class, whose steps are protected virtual functions.
class Job {
public:
    virtual ~Job() {}
    int run(int n);
    const std::string& name() const { return name_; }
    int step() const { return step_; }
protected:
    explicit Job(const std::string& name, int step = 3) : name_(name), step_(step) {}
    virtual int doStep(int i) = 0;
    virtual int finish(int sum) { return sum + step_; }
private:
    std::string name_;
    int step_;
};
int run_job(Job& j, int n);

// No virtual destructor.
class Plain {
public:
    virtual int value() { return 7; }
};
int plain_value(Plain* p);

// A class a factory function makes, and a function that frees one.
class Gadget {
public:
    explicit Gadget(int n = 1) : n_(n) {}
    virtual ~Gadget();
    virtual int spin(int v);
private:
    int n_;
};
Gadget* make_gadget(int n);
void delete_gadget(Gadget* g);
int spin_gadget(Gadget& g, int v);

// Two bases, a virtual base, and a covariant return.
class Reader { public: virtual ~Reader() {} virtual int read() = 0; };
class Writer { public: virtual ~Writer() {} virtual int write(int v) = 0; };
class Stream : public Reader, public Writer { public: int kind() const { return 2; } };
int copy_one(Stream& s);                          // through both bases
class Root { public: virtual ~Root() {} virtual int depth() const { return 1; } virtual Root* self() { return this; } };
class Leaf : public virtual Root { public: int depth() const override; Leaf* self() override { return this; } };
int root_depth(Root& r);

// Refused.
class Sealed final { public: virtual ~Sealed() {} virtual int f() { return 1; } };
struct Big { double a[4]; };
class Maker { public: virtual ~Maker() {} virtual Big make() = 0; };          // a class by value, pure
class Hidden { public: virtual ~Hidden() {} int go() { return secret(); } private: virtual int secret() = 0; };
class Locked { public: virtual ~Locked() {} virtual int f() { return 1; } private: Locked(); Locked(const Locked&); };
// Not refused, less two functions.
class Partly {
public:
    virtual ~Partly() {}
    virtual Big big() { return Big(); }
    virtual int open() { return 1; }
};
class PartlyFixed : public Partly { public: int fixed() { return 5; } virtual int sealed() final { return 6; } };
int touch(Sealed*, Maker*, Hidden*, Locked*, Partly*, PartlyFixed*, Leaf*, Data*, Counted*);

}  // namespace vo
