#include "upcast.hpp"
#include <stdexcept>
namespace up {
namespace { int alive = 0; std::shared_ptr<Base> kept; }
Named::~Named() = default;
Base::~Base() = default;
int Base::id() const { return n; }
Derived::Derived() { n = 2; ++alive; }
Derived::~Derived() { --alive; }
int Derived::id() const { return n * 100 + own; }
Virtual::~Virtual() = default;
int Virtual::id() const { return n * 100 + own; }
Other::~Other() = default;
int Other::id() const { return v; }
Plain::~Plain() = default;
Seen::~Seen() = default;
int Seen::seen() const { return s; }
SeenDerived::SeenDerived() { s = 61; }
SeenDerived::~SeenDerived() = default;
PlainDerived::~PlainDerived() = default;

int live() { return alive; }
std::shared_ptr<Derived> make_derived() { return std::make_shared<Derived>(); }
std::shared_ptr<Derived> make_empty() { return nullptr; }
std::shared_ptr<Virtual> make_virtual() { return std::make_shared<Virtual>(); }
std::shared_ptr<Other> make_other() { return std::make_shared<Other>(); }
std::shared_ptr<SeenDerived> make_seen() { return std::make_shared<SeenDerived>(); }
std::unique_ptr<Derived> make_unique_derived() { return std::unique_ptr<Derived>(new Derived); }
std::unique_ptr<PlainDerived> make_unique_plain() { return std::unique_ptr<PlainDerived>(new PlainDerived); }
std::vector<std::shared_ptr<Derived>> make_many(int n) {
    std::vector<std::shared_ptr<Derived>> v;
    for (int i = 0; i < n; ++i) { v.push_back(std::make_shared<Derived>()); v.back()->own = i; }
    return v;
}

int use(std::shared_ptr<Base> b) { return b ? b->id() : -1; }
long owners(std::shared_ptr<Base> b) { return b.use_count(); }
int use_const(std::shared_ptr<const Base> b) { return b->id(); }
int use_ref(const std::shared_ptr<Base>& b) { return b ? b->id() : -1; }
long owners_ref(const std::shared_ptr<Base>& b) { return b.use_count(); }
int use_ref_noexcept(const std::shared_ptr<Base>& b) noexcept { return b->id(); }
int use_rvalue(std::shared_ptr<Base>&& b) { std::shared_ptr<Base> mine = std::move(b); return mine->id(); }
int throws_after(std::shared_ptr<Base> b) { throw std::runtime_error("id " + std::to_string(b->id())); }
void keep(std::shared_ptr<Base> b) { kept = std::move(b); }
int kept_id() { return kept ? kept->id() : -1; }
void drop() { kept.reset(); }
int take_unique(std::unique_ptr<Base> b) { return b->id(); }
int take_plain(std::unique_ptr<Plain> b) { return b->p; }
int use_other(const std::shared_ptr<Other>& o) { return o->id(); }
int see(const std::shared_ptr<Seen>& s) { return s->seen(); }
int pick(const std::shared_ptr<Seen>& s) { return s->seen(); }
int pick(const std::shared_ptr<Other>& o) { return 1000 + o->id(); }

Holder::Holder(std::shared_ptr<Base> b) : held(std::move(b)) {}
Holder::~Holder() = default;
int Holder::id() const { return held->id(); }
int Holder::set(const std::shared_ptr<Base>& b) { int was = held->id(); held = b; return was; }
}  // namespace up
