#include "texts.hpp"

#include <cstring>
#include <stdexcept>

namespace tp {

void append(std::string& s, const char* t) { s += t; }
std::string swap_out(std::string& s, const std::string& with) { std::string old = s; s = with; return old; }
void fail_after(std::string& s) { s = "written before the throw"; throw std::runtime_error("no"); }
void cross(std::string& a, std::string& b) { a.swap(b); }
Sink::Sink(std::string& out) : out_(out) {}
Sink::~Sink() {}
void Sink::put(const char* t) { out_ += t; }
int which_ref(std::string& s) { s += "!"; return 1; }
int which_ref(const std::string&) { return 2; }
int which_out(std::string& s) { s += "!"; return 1; }
int which_out(int* p) { *p += 1; return 2; }

int total(const std::vector<std::string_view>& v) { int t = 0; for (auto& s : v) t += (int)s.size(); return t; }
template <class V> static std::string join(const V& v) { std::string o; for (auto& s : v) { o += s; o += '|'; } return o; }
std::string joined(std::vector<std::string_view> v) { return join(v); }
std::vector<std::string_view> words(const std::string& s) {
    std::vector<std::string_view> out;
    std::string_view v(s);
    while (!v.empty()) {
        std::size_t n = v.find(' ');
        out.push_back(v.substr(0, n));
        v.remove_prefix(n == std::string_view::npos ? v.size() : n + 1);
    }
    return out;
}
std::vector<std::string_view> fixed_words() { return {"one", "", "drei"}; }
const std::vector<std::string_view>& kept_words() { static const std::vector<std::string_view> v = {"kept", "words"}; return v; }
std::string joined_span(std::span<const std::string_view> v) { return join(v); }
std::string joined_list(std::initializer_list<std::string_view> v) { return join(v); }
std::size_t wide_total(const std::vector<std::wstring_view>& v) { std::size_t t = 0; for (auto& s : v) t += s.size(); return t; }
std::size_t nested_total(const std::vector<std::vector<std::string_view>>& v) {
    std::size_t t = 0;
    for (auto& r : v) for (auto& s : r) t += s.size();
    return t;
}
int which_words(const std::vector<std::string_view>&) { return 1; }
int which_words(const std::vector<std::string>&) { return 2; }

std::size_t path_length(const std::filesystem::path& p) { return p.native().size(); }
std::string path_extension(std::filesystem::path p) { return p.extension().string(); }
std::filesystem::path path_join(const std::filesystem::path& a, const std::filesystem::path& b) { return a / b; }
const std::filesystem::path& path_kept() { static const std::filesystem::path p("a/kept/pfad é"); return p; }
void path_up(std::filesystem::path& p) { p = p.parent_path(); }
static const std::filesystem::path* g_path = nullptr;
void path_keep(const std::filesystem::path& p) { g_path = &p; }
std::size_t path_kept_length() { return g_path->native().size(); }
int which_path(const std::filesystem::path&) { return 1; }
int which_path(const std::string&) { return 2; }
int which_path_c(std::filesystem::path) { return 1; }
int which_path_c(const char*) { return 2; }
int which_path_in(const std::filesystem::path&) { return 1; }
int which_path_in(std::istream&) { return 2; }
int which_path_int(const std::filesystem::path&) { return 1; }
int which_path_int(int) { return 2; }

std::size_t wlen(const std::wstring& s) { return s.size(); }
std::wstring wtwice(std::wstring s) { return s + s; }
std::u8string u8twice(const std::u8string& s) { return s + s; }
std::u16string u16twice(const std::u16string& s) { return s + s; }
std::u32string u32twice(const std::u32string& s) { return s + s; }
std::wstring wlong(int n) { return std::wstring((std::size_t)n, L'\u20ac'); }
const std::wstring& wkept() { static const std::wstring s = L"kept \u00e9\u20ac\U0001F600"; return s; }
template <class S> static long sum(const S& s) { long t = 0; for (auto c : s) t += (long)c; return t; }
long wsum(const std::wstring& s) { return sum(s); }
long u16sum(std::u16string s) { return sum(s); }
std::size_t wview_len(std::wstring_view v) { return v.size(); }
long u16view_sum(const std::u16string_view& v) { return sum(v); }
void wappend(std::wstring& s, const std::wstring& t) { s += t; }
int which_wide(const std::wstring&) { return 1; }
int which_wide(const std::string&) { return 2; }
int which_wide_int(const std::wstring&) { return 1; }
int which_wide_int(int) { return 2; }

static long g_labels = 0;
Label::Label(const char* s, std::size_t n) : data_(new char[n + 1]), size_(n) { std::memcpy(data_, s, n); ++g_labels; }
Label::Label(const Label& o) : Label(o.data_, o.size_) {}
Label::~Label() { std::memset(data_, '#', size_); delete[] data_; --g_labels; }
std::size_t label_length(const Label& l) { return l.size(); }
std::size_t label_length_value(Label l) { return l.size(); }
Label label_twice(const Label& l) { std::string s(l.data(), l.size()); s += s; return Label(s.data(), s.size()); }
long labels_alive() noexcept { return g_labels; }

Entry make_entry(int id) { return Entry{id, L"title \u20ac", u"code \U0001F600", "dir/file.txt", U"mark \U0001F600"}; }
Entry& shared_entry() { static Entry e = make_entry(7); return e; }
std::size_t entry_title_length(const Entry& e) { return e.title.size(); }

}  // namespace tp
