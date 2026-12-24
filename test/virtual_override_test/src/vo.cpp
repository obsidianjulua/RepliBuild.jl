#include "vo.hpp"
#include <atomic>
#include <thread>

namespace vo {

int alive = 0;
static Listener* kept = nullptr;
static Tracked* owned = nullptr;
static std::thread worker;
static std::atomic<int> calls{0};

int fire(Listener& l, int v) { l.onValue(v); return v + 1; }
int ask(Listener* l, int id, double weight) { Data d = {id, weight}; return l->onData(d, Mode::automatic); }
int ask_noexcept(Listener& l, int id) noexcept { Data d = {id, 0.5}; return l.onData(d, Mode::on); }
std::string text(Listener& l, const std::string& s) { return l.onText(s); }
int quiet(Listener& l, int v) { return l.onQuiet(v); }
int fire_on_thread(Listener& l, int v) { std::thread t([&] { l.onValue(v); }); t.join(); return v + 1; }
void keep(Listener* l) { kept = l; }
int fire_kept(int v) { if (!kept) return -1; kept->onValue(v); return v; }
void start_worker(int rounds) {
    calls = 0;
    Listener* l = kept;
    worker = std::thread([=] { for (int i = 0; i < rounds; ++i) { l->onValue(i); ++calls; } });
}
int stop_worker() { worker.join(); return calls; }
int swallow(Listener& l, int v) { try { l.onValue(v); } catch (...) { return 1; } return 0; }

int listeners = 0;
static std::shared_ptr<Listener> held;
static std::unique_ptr<Listener> sole;
static std::shared_ptr<Plain> plain;
void keep_shared(std::shared_ptr<Listener> l) { held = std::move(l); }
void keep_shared_ref(const std::shared_ptr<Listener>& l) { held = l; }
void keep_unique(std::unique_ptr<Listener> l) { sole = std::move(l); }
int fire_held(int v) { int n = 0; if (held) { held->onValue(v); ++n; } if (sole) { sole->onValue(v); ++n; } return n; }
long held_count() { return held.use_count(); }
void drop_held() { held.reset(); sole.reset(); plain.reset(); }
void drop_held_on_thread() { std::thread t([] { held.reset(); sole.reset(); }); t.join(); }
void keep_plain(std::shared_ptr<Plain> p) { plain = std::move(p); }
int plain_held() { return plain ? plain->value() : -1; }
void take_plain(std::unique_ptr<Plain> p) { p.reset(); }

Tracked::Tracked() { ++alive; }
Tracked::~Tracked() { --alive; }
int Tracked::weight() const { return 10; }
int Tracked::scale(int v) { return v * 2; }
double Tracked::scale(double v) { return v * 0.5; }
int Tracked::peek() { return 1; }
int Tracked::peek() const { return 2; }
int weigh(const Tracked& t) { return t.total(); }
int scale_int(Tracked& t, int v) { return t.scale(v); }
double scale_double(Tracked& t, double v) { return t.scale(v); }
int peek_both(Tracked& t) { return t.peek() * 10 + static_cast<const Tracked&>(t).peek(); }
void own(Tracked* t) { owned = t; }
void drop_owned() { delete owned; owned = nullptr; }

int Job::run(int n) { int sum = 0; for (int i = 0; i < n; ++i) sum += doStep(i); return finish(sum); }
int run_job(Job& j, int n) { return j.run(n); }

int plain_value(Plain* p) { return p->value(); }
Gadget::~Gadget() {}
int Gadget::spin(int v) { return v + n_; }
Gadget* make_gadget(int n) { return new Gadget(n); }
void delete_gadget(Gadget* g) { delete g; }
int spin_gadget(Gadget& g, int v) { return g.spin(v); }
int copy_one(Stream& s) { Reader& r = s; Writer& w = s; return w.write(r.read()); }
int Leaf::depth() const { return 2; }
int root_depth(Root& r) { return r.self()->depth(); }

int touch(Sealed*, Maker*, Hidden*, Locked*, Partly* p, PartlyFixed*, Leaf*, Data*, Counted*) { return p ? p->open() : 0; }

}  // namespace vo
