#include "shapes.h"
#define GU_NOTE_TEXT std::string
#include "note.h"

namespace gu {

Rect::Rect(int side) : w_(side), h_(side) {}
Hidden::Hidden(int v) : v_(v) {}
Gauge::Gauge(int v) : v_(v) {}

Tagged::Tagged(int tag) : tag_(tag) {}
Tagged::~Tagged() {}
int Tagged::tag() const { return tag_; }

static void *last_new = nullptr;
static int live_nodes = 0;
void *Node::operator new(std::size_t n) { last_new = ::operator new(n); return last_new; }
void Node::operator delete(void *p) { ::operator delete(p); }
Node::Node(int v, int tag) : Tagged(tag), v_(v), heap_(this == last_new) { last_new = nullptr; ++live_nodes; }
Node::~Node() { --live_nodes; }
bool Node::on_heap() const { return heap_; }
int Node::value() const { return v_; }
int Node::live() { return live_nodes; }
int node_value(const Node &n) { return n.value(); }
int node_ptr_value(Node *n) { return n->value() + 1; }

Store::Store(int n) : n_(n) {}
int Store::open(const char *path, int mode) {
    int n = 0;
    while (path[n] != 0) ++n;
    return n * 10 + mode;
}
int Store::open(Handle *h) { return h->v; }
int Store::count(int extra) { return 100 + extra; }
int Hidden::value() const { return v_; }
int Hidden::doubled() const { return 2 * v_; }
int Rect::scaled(int k, int extra) const { return w_ * h_ * k + extra; }
int Rect::grow(int dw, int dh) { w_ += dw; h_ += dh; return w_ * h_; }

static int live_labels = 0;
Label::Label(const char *s) : text_(s) { ++live_labels; }
Label::Label(const Label &other) : text_(other.text_) { ++live_labels; }
Label::~Label() { --live_labels; }
int Label::size() const { return static_cast<int>(text_.size()); }
int Label::alive() { return live_labels; }

Label make_label(const char *s) { return Label(s); }
int label_size_of(Label l) { return l.size(); }
extern "C" const Label *gu_shared_label() { static Label kept("kept"); return &kept; }

int text_length(const std::string &s) { return static_cast<int>(s.size()); }
std::string shout(const std::string &s) {
    std::string out;
    for (char c : s) out += (c >= 'a' && c <= 'z') ? char(c - 'a' + 'A') : c;
    return out + "!";
}
int vsum(const std::vector<int> &v) {
    int t = 0;
    for (int x : v) t += x;
    return t;
}
std::vector<int> iota(int n) {
    std::vector<int> out;
    for (int i = 0; i < n; ++i) out.push_back(i);
    return out;
}

int Note::length() const { return static_cast<int>(s_.size()); }
int note_length(const char *s) { return Note(s).length(); }

long cell_twice(Cell c) { return 2 * c.get(); }

Acc::Acc(double x) : x_(x) {}
Acc::~Acc() {}
double Acc::get() const { return x_; }

thread_local int tls_hits = 0;
int bump_hits() { return ++tls_hits; }

}  // namespace gu
