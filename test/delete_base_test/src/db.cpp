#include "db.h"
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>

namespace db {

static std::mutex lock;             // finalizers run on any thread
static std::string events;
static std::atomic<long> n_made{0}, n_ended{0}, n_parts{0};
static void say(const char* what) {
    std::lock_guard<std::mutex> g(lock);
    if (events.size() > 4096) events.clear();
    if (!events.empty()) events += ' ';
    events += what;
}
const char* take_log() {
    static std::string out;
    std::lock_guard<std::mutex> g(lock);
    out.swap(events);
    events.clear();
    return out.c_str();
}
long made() { return n_made; }
long ended() { return n_ended; }
long parts() { return n_parts; }

void* Counted::operator new(std::size_t n) { return std::malloc(n); }
void Counted::operator delete(void* p) { say("free"); std::free(p); }
void give_back(void* p) { std::free(p); }

struct Part {
    Part() { ++n_parts; ++n_made; }
    ~Part() { --n_parts; say("~Part"); }
};
struct Own {                        // the last thing a derived object's own destructor says
    const char* name;
    explicit Own(const char* n) : name(n) {}
    ~Own() { ++n_ended; say(name); }
};

Store::~Store() { say("~Store"); }
struct FileStore : Store { Part part; Own own{"~FileStore"}; int size() const override { return 3; } };
Store* open_store() { return new FileStore; }
int store_size(const Store* s) { return s->size(); }

Node::Node(int id) : id_(id) {}
Node::~Node() { say("~Node"); }
int Node::id() const { return id_; }
struct Big : Node { Part part; Own own{"~Big"}; Big() : Node(2) {} int id() const override { return 2; } };
Node* open_node() { return new Big; }
Node* plain_node() { return new Node(1); }
Node* cpp_same(Node* n) { return n; }

Left::~Left() { say("~Left"); }
Right::~Right() { say("~Right"); }
int Right::r() const { return rv; }
struct Both : Left, Right { Part part; Own own{"~Both"}; int r() const override { return 22; } };
Right* open_right() { return new Both; }

Top::~Top() { say("~Top"); }
int Top::top() const { return t; }
struct Bottom : virtual Top { Part part; Own own{"~Bottom"}; int top() const override { return 33; } };
Top* open_top() { return new Bottom; }

Shared::~Shared() { say("~Shared"); }
int Shared::count() const { return n; }
struct SharedBig : Shared { Part part; Own own{"~SharedBig"}; int count() const override { return 44; } };
Shared* open_shared() { return new SharedBig; }

Held::~Held() { say("~Held"); }
struct HeldBig : Held { Part part; Own own{"~HeldBig"}; int refs() const override { return 55; } };
Held* open_held() { return new HeldBig; }

Locked::Locked() {}
Locked::~Locked() { say("~Locked"); }
Locked* Locked::open() { return new Locked; }
int Locked::key() const { return 66; }
void Locked::shut(Locked* k) { delete k; }

Handle::~Handle() { say("~Handle"); }
struct FileHandle : Handle { Part part; Own own{"~FileHandle"}; int fd() const override { return 77; } };
Handle* open_handle() { return new FileHandle; }
void destroy_handle(Handle* h) { say("destroy_handle"); delete h; }

Loose::Loose(int v) : v_(v) {}
Loose::~Loose() { say("~Loose"); }
Loose* open_loose() { return new Loose(8); }

Rect::Rect(double w, double h) : w_(w), h_(h) {}
Rect::~Rect() { say("~Rect"); }
double Rect::area() const { return w_ * h_; }

struct Hidden : Counted { virtual ~Hidden(); virtual int h() const; };
Hidden::~Hidden() { say("~Hidden"); }
int Hidden::h() const { return 88; }
struct HiddenMore : Hidden { virtual ~HiddenMore(); };
HiddenMore::~HiddenMore() { say("~HiddenMore"); }
Hidden* open_hidden() { return new Hidden; }

struct HiddenAbs : Counted { virtual ~HiddenAbs(); virtual int a() const = 0; };
HiddenAbs::~HiddenAbs() { say("~HiddenAbs"); }
struct HiddenAbsImpl : HiddenAbs { int a() const override { return 99; } };
HiddenAbs* open_hidden_abs() { return new HiddenAbsImpl; }
void drop_hidden_abs(HiddenAbs* h) { delete h; }

}  // namespace db

db::Rect* make_rect(double w, double h) { return new db::Rect(w, h); }
db::Node* c_open_node() { return db::open_node(); }
