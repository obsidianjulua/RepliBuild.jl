#include "sn.hpp"
namespace sn {
Directory::Context::Context(Directory* d) : dir(d), active(true), wait(false), prev(nullptr), next(nullptr) {}
int Directory::Context::depth() const { return dir ? dir->id * 10 : -1; }
Directory::Directory(int i) : id(i) {}
Directory::Status Directory::status() const { return id > 0 ? kOpen : kClosed; }
Pad::Context::Context(bool i) : fInteractive(i), saved(nullptr) {}
bool Pad::Context::interactive() const { return fInteractive; }
Pad::Pad() : n(0) {}
Combo::Combo(int kk) : Pad(), Pad::Context(true), k(kk) {}
Combo* combo_new(int k) { return new Combo(k); }
Pad::Status Pad::status() const { return kHidden; }
Directory::Context dir_context(Directory* d) { return Directory::Context(d); }
Pad::Context pad_context(bool i) { return Pad::Context(i); }
int depth_of(const Directory::Context& c) { return c.depth(); }
bool is_interactive(const Pad::Context& c) { return c.interactive(); }
long sizes() { return 1000L * sizeof(Directory::Context) + sizeof(Pad::Context); }
Directory* directory_new(int id) { return new Directory(id); }
void directory_delete(Directory* d) { delete d; }
int status_code(Directory::Status s) { return static_cast<int>(s) + 100; }
int pad_status_code(Pad::Status s) { return static_cast<int>(s) + 200; }
int dir_mode_code(Directory::Mode m) { return static_cast<int>(m) + 300; }
int pad_mode_code(Pad::Mode m) { return static_cast<int>(m) + 400; }
Pad::Mode pad_mode(int edit) { return edit ? Pad::kEdit : Pad::kNone; }
int int_row(ints::Row r) { return r.c.v * 10 + r.n; }
float real_row(reals::Row r) { return r.c.v * 2.0f + r.n; }
reals::Row make_real_row(float v, int n) { return reals::Row{reals::Cell{v}, n}; }
int dir_limit() { return Directory::kLimit + Directory::kMaxDepth + (Directory::kOnHeap >> 24) + Pad::kLimit * 0 + Pad::kMaxDepth * 0; }
unsigned pad_big() { return Pad::kBig; }
int objbits_code(EObjBits b) { return static_cast<int>(b) + 500; }
int tone_code(Tone t) { return static_cast<int>(t) + 800; }
int dir_bits_code(Directory::EStatusBits b) { return static_cast<int>(b) + 600; }
int pad_bits_code(Pad::EStatusBits b) { return static_cast<int>(b) + 700; }
Directory::Walker::~Walker() {}
int Directory::Walker::first() const { return 10 + base; }
int Directory::Walker::second() const { return 11 + base; }
Pad::Walker::~Walker() {}
int Pad::Walker::only() const { return 7; }
namespace { struct Deep : Directory::Walker { int second() const override { return 22; } }; }
Directory::Walker* dir_walker() { return new Directory::Walker(); }
Directory::Walker* deep_walker() { return new Deep(); }
Pad::Walker* pad_walker() { return new Pad::Walker(); }
}
