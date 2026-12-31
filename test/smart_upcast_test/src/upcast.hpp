// Classes a library hands out behind smart pointers to the class it made, and takes
// behind smart pointers to a base (the Hub's concurrencpp: `runtime` gives a
// `std::shared_ptr<manual_executor>`, its timers take a `std::shared_ptr<executor>`).
#pragma once
#include <memory>
#include <vector>
namespace up {

struct Named { virtual ~Named(); int tag = 90; };
struct Base { virtual ~Base(); virtual int id() const; int n = 1; };
// `Base` is not at the start of a `Derived`: its pointer is another address.
struct Derived : Named, Base { Derived(); ~Derived() override; int id() const override; int own = 7; };
// ...and here only the object says where it is.
struct Virtual : virtual Base { ~Virtual() override; int id() const override; int own = 8; };
struct Other { virtual ~Other(); int id() const; int v = 5; };
// A base that cannot delete what derives from it.
struct Plain { ~Plain(); int p = 3; };
struct PlainDerived : Plain { ~PlainDerived(); int q = 4; };
// A base the library takes only by reference, whose smart pointer it never gives out.
struct Seen { ~Seen(); int seen() const; int s = 6; };
struct SeenDerived : Named, Seen { SeenDerived(); ~SeenDerived() override; };

int live();                                         // the Derived objects there are

std::shared_ptr<Derived> make_derived();
std::shared_ptr<Derived> make_empty();
std::shared_ptr<Virtual> make_virtual();
std::shared_ptr<Other> make_other();
std::shared_ptr<SeenDerived> make_seen();
std::unique_ptr<Derived> make_unique_derived();
std::unique_ptr<PlainDerived> make_unique_plain();
std::vector<std::shared_ptr<Derived>> make_many(int n);

int use(std::shared_ptr<Base> b);                   // b->id(), or -1 for an empty one
long owners(std::shared_ptr<Base> b);
int use_const(std::shared_ptr<const Base> b);
int use_ref(const std::shared_ptr<Base>& b);
long owners_ref(const std::shared_ptr<Base>& b);
int use_ref_noexcept(const std::shared_ptr<Base>& b) noexcept;
int use_rvalue(std::shared_ptr<Base>&& b);
int throws_after(std::shared_ptr<Base> b);          // throws
void keep(std::shared_ptr<Base> b);
int kept_id();
void drop();
int take_unique(std::unique_ptr<Base> b);
int take_plain(std::unique_ptr<Plain> b);
int use_other(const std::shared_ptr<Other>& o);

int see(const std::shared_ptr<Seen>& s);
// Two overloads a held smart pointer could be for.
int pick(const std::shared_ptr<Seen>& s);
int pick(const std::shared_ptr<Other>& o);

struct Holder {
    explicit Holder(std::shared_ptr<Base> b);
    ~Holder();
    int id() const;
    int set(const std::shared_ptr<Base>& b);        // the id of the one before
    std::shared_ptr<Base> held;
};

}  // namespace up
