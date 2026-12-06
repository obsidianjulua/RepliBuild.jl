#include "text.hpp"

#include <cctype>
#include <cstdlib>
#include <cstring>

namespace txt {

static long g_live = 0;
long live_blocks() noexcept { return g_live; }
void* counted_allocate(std::size_t bytes) { ++g_live; return std::malloc(bytes ? bytes : 1); }
void counted_deallocate(void* p) noexcept { --g_live; std::free(p); }

Owner::Owner(const char* s, std::size_t n) : data_(static_cast<char*>(std::malloc(n ? n : 1))), size_(n) {
    std::memcpy(data_, s, n);
}
Owner::Owner(const Owner& o) : Owner(o.data_, o.size_) {}
Owner::~Owner() { std::free(data_); }

std::size_t view_length(std::string_view v) { return v.size(); }
int view_count(const std::string_view& v, char c) {
    int n = 0;
    for (char x : v) n += (x == c);
    return n;
}
std::string view_upper(std::string_view v) {
    std::string out(v);
    for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return out;
}
long view_sum(std::string_view a, int k, const std::string_view& b) {
    long s = k;
    for (unsigned char c : a) s += c;
    for (unsigned char c : b) s += 1000L * c;
    return s;
}
std::size_t view_length_quiet(std::string_view v) noexcept { return v.size(); }
const char* view_data(std::string_view v) { return v.data(); }
std::size_t own_view_length(View v) { return v.size(); }
int own_view_first(const View& v) { return v.size() ? static_cast<unsigned char>(v.data()[0]) : -1; }
std::size_t wide_length(std::wstring_view v) { return v.size(); }
std::size_t entry_hash(Entry e) { return e.hash + (e.key ? std::strlen(e.key) : 0); }
std::size_t owner_length(const Owner& o) { return o.size(); }
std::size_t bytes_length(Bytes b) { return b.size(); }
int kind_of(const char* s) { return s ? 1 : 0; }
int kind_of(std::string_view s) { return 2 + static_cast<int>(s.size()); }
int pick(Which w) { return 20 + static_cast<int>(w); }
int pick(const char* s) { return s ? 10 : 0; }
int pick(std::string_view s) { return 30 + static_cast<int>(s.size()); }

std::size_t own_length(const OwnString& s) { return s.size(); }
OwnString own_twice(OwnString s) { return s + s; }
int own_first(const OwnString& s) { return s.empty() ? -1 : static_cast<unsigned char>(s[0]); }

Named::Named(const char* n) : name_(n), tag_("a tag that is longer than the short buffer of a string"), wide_(L"wide") {}
const std::string& Named::name() const { return name_; }
const std::string& Named::name_quiet() const noexcept { return name_; }
std::string& Named::name_writable() { return name_; }
const std::string* Named::name_address() const { return &name_; }
void Named::rename(const std::string& n) { name_ = n; }
const OwnString& Named::tag() const { return tag_; }
const std::wstring& Named::wide() const { return wide_; }

Named& shared_named() {
    static Named n("the shared one");
    return n;
}
const std::string& greeting() {
    static const std::string g("hello from the library, in more characters than a short string holds");
    return g;
}

}  // namespace txt
