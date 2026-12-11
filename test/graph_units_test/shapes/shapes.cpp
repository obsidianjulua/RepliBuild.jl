#include "shapes.h"
#include "note.h"

namespace gu {

Rect::Rect(int side) : w_(side), h_(side) {}
Hidden::Hidden(int v) : v_(v) {}
Gauge::Gauge(int v) : v_(v) {}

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

thread_local int tls_hits = 0;
int bump_hits() { return ++tls_hits; }

}  // namespace gu
