#include "back.hpp"

#include <cstdlib>
#include <cstring>

namespace tvb {

static const char NUL_INSIDE[] = {'a', '\0', 'b', '\0', 'c'};
static const char LONG[] = "a text much longer than the buffer a short string keeps inside itself";

Owner::Owner(const char* s, std::size_t n) : data_(static_cast<char*>(std::malloc(n ? n : 1))), size_(n) {
    std::memcpy(data_, s, n);
}
Owner::Owner(const Owner& o) : Owner(o.data_, o.size_) {}
Owner::~Owner() { std::free(data_); }
Entry entry() { return Entry{"key", 7}; }
Owner owner() { return Owner("owned", 5); }
Bytes bytes() { return Bytes("bytes", 5); }
std::wstring_view wide() { return L"wide"; }

std::string_view word(int i) {
    switch (i) {
        case 0: return std::string_view("", 0);
        case 1: return std::string_view(NUL_INSIDE, sizeof NUL_INSIDE);
        case 2: return LONG;
        default: return "word";
    }
}
std::string_view nothing() { return std::string_view(); }
std::string_view word_quiet() noexcept { return "quiet"; }

static std::string g_text = "kept";
static std::string_view g_view = g_text;
static Slice g_slice(g_text.data(), g_text.size());
const std::string_view& kept() { return g_view; }
const std::string_view& kept_quiet() noexcept { return g_view; }
const Slice& kept_slice() { return g_slice; }
void keep(const char* s) {
    g_text = s;
    g_view = g_text;
    g_slice = Slice(g_text.data(), g_text.size());
}
Slice slice(int i) {
    std::string_view v = word(i);
    return i < 0 ? Slice() : Slice(v.data(), v.size());
}

std::string_view trimmed(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}
std::string_view after_space(const std::string& s) { return std::string_view(s).substr(s.find(' ') + 1); }
Slice own_tail(const std::string& s, std::size_t n) { return Slice(s.data() + n, s.size() - n); }

std::string_view label(int) { return "int"; }
const char* label(double) { return "double"; }
std::string label(const Entry&) { return "entry"; }
std::string_view title() { return "title"; }
int title_struct() { return 42; }

Node::~Node() {}
std::string_view Node::kind() const { return "node"; }
const Slice& Node::tag() const { return g_slice; }
std::string_view Leaf::kind() const { return "leaf"; }
Node* shared_leaf() {
    static Leaf l("the shared leaf, with a name longer than the short buffer");
    return &l;
}

static Msg msg(int level, const char* payload) {
    return Msg{level, payload, Slice(NUL_INSIDE, sizeof NUL_INSIDE), Bytes("raw", 3)};
}
Envelope envelope(const char* owned) { return Envelope{owned, msg(3, "the payload"), LONG, Slice()}; }
Envelope* shared_envelope() {
    static Envelope e = envelope("the shared one");
    return &e;
}
void set_payload(Msg& m, const char* s) {
    static std::string text;
    text = s;
    m.payload = text;
}
int each(const std::function<int(const Msg&)>& f, int n) {
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        std::string text = "message " + std::to_string(i);
        sum += f(msg(i, text.c_str()));
    }
    return sum;
}
std::vector<std::string_view> words() { return {"one", "two"}; }

}  // namespace tvb
