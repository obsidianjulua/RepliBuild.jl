#include "values.hpp"

namespace ve {

int BitSet::live = 0;
static std::string said;
static Flags the_kept = {true, true, false};
static const Flags* address = nullptr;

static bool pattern(int i) { return i % 3 == 0 || i % 7 == 2; }
template <class T> static std::string bits(const T& v) { std::string s; for (bool b : v) s += b ? '1' : '0'; return s; }
template <class T> static int note(const char* what, const T& v) {
    said = std::string(what) + ":" + bits(v);
    int n = 0;
    for (bool b : v) n += b;
    return n;
}
std::string record() { return said; }
int live_bitsets() { return BitSet::live; }

int take(const Flags& v) { return note("const&", v); }
int take_value(Flags v) { v.push_back(true); return note("value", v); }
int take_rvalue(Flags&& v) { Flags w(static_cast<Flags&&>(v)); return note("&&", w); }
int quiet(const Flags& v) noexcept { return static_cast<int>(v.size()); }
Flags make(int n) { Flags v; for (int i = 0; i < n; ++i) v.push_back(pattern(i)); return v; }
const Flags& kept() { return the_kept; }
Flags& library_flags() { return the_kept; }
void set_kept(const Flags& v) { the_kept = v; }
void flip(Flags& v) { v.flip(); v.push_back(true); }
void clear(Flags& v) { v.clear(); }
Flags flip_and_count(Flags& v) { Flags was = v; v.flip(); return was; }
void flip_then_throw(Flags& v) { v.flip(); throw std::string("no"); }
void two_out(Flags& a, Flags& b) { a.assign(2, true); b.assign(3, false); }
void keep(const Flags& v) { address = &v; }
int kept_count() { return note("kept", *address); }

int take_rows(const std::vector<Flags>& v) { said = "rows"; for (const Flags& f : v) said += ":" + bits(f); return static_cast<int>(v.size()); }
std::vector<Flags> make_rows() { return {make(3), Flags(), make(65)}; }
int take_named(const std::map<int, Flags>& m) { said = "named"; for (const auto& e : m) said += ":" + std::to_string(e.first) + "=" + bits(e.second); return static_cast<int>(m.size()); }
std::map<int, Flags> make_named() { return {{2, make(4)}, {-1, Flags()}}; }
int take_maybe(const std::optional<Flags>& m) { said = m ? "some:" + bits(*m.operator->()) : "none"; return m ? 1 : 0; }
std::optional<Flags> make_maybe(bool some) { return some ? std::optional<Flags>(make(5)) : std::nullopt; }

int take_bitset(const BitSet& b) { return note("bitset", b); }
int take_bitset_value(BitSet b) { b.push_back(true); return note("bitset value", b); }
BitSet make_bitset(int n) { BitSet b; for (int i = 0; i < n; ++i) b.push_back(pattern(i)); return b; }
void flip_bitset(BitSet& b) { BitSet o; for (bool x : b) o.push_back(!x); b = o; }
int take_members(const Members& m) { int s = 0; for (int i : m) s += i; return s; }
Members make_members() { Members m; m.insert(200); m.insert(3); m.insert(64); return m; }
int take_plain(const Plain& p) { return note("plain", p); }
Plain make_plain() { Plain p; p.push_back(true); p.push_back(false); return p; }
int take_countdown(const Countdown& c) { int s = 0; for (int i : c) s += i; return s; }
Countdown make_countdown(int n) { return Countdown(n); }
int take_latch(const Latch& l) { int s = 0; for (int i : l) s += i; return s; }

Holder::Holder() { rows.push_back(Flags{true}); rows.push_back(Flags{false, true}); }
std::string Holder::shown() const { std::string s = bits(flags); for (const Flags& r : rows) s += "/" + bits(r); return s; }
Holder* new_holder() { return new Holder(); }
void delete_holder(Holder* h) { delete h; }

int o_int(Flags v) { note("flags", v); return 1; }
int o_int(std::vector<int> v) { said = "ints:" + std::to_string(v.size()); return 2; }
int o_char(const Flags& v) { note("flags", v); return 1; }
int o_char(const std::vector<char>& v) { said = "chars:" + std::to_string(v.size()); return 2; }
int o_uchar(const Flags& v) { note("flags", v); return 1; }
int o_uchar(const std::vector<unsigned char>& v) { said = "uchars:" + std::to_string(v.size()); return 2; }
int o_ptr(const Flags& v) { note("flags", v); return 1; }
int o_ptr(const bool* p) { said = std::string("pointer:") + (p && p[0] ? "1" : "0"); return 2; }
int o_list(const Flags& v) { note("flags", v); return 1; }
int o_list(std::initializer_list<bool> v) { note("list", v); return 2; }
int o_span(const Flags& v) { note("flags", v); return 1; }
int o_span(std::span<const bool> v) { note("span", v); return 2; }
int o_deque(const Flags& v) { note("flags", v); return 1; }
int o_deque(const std::deque<bool>& v) { note("deque", v); return 2; }
int o_num(const Flags& v) { note("flags", v); return 1; }
int o_num(int n) { said = "int:" + std::to_string(n); return 2; }
int o_num(const std::string& s) { said = "string:" + s; return 3; }
int o_void(const Flags& v) { note("flags", v); return 1; }
int o_void(const void* p) { said = p ? "void" : "null"; return 2; }
int o_twin(const Flags& v) { note("read", v); return 1; }
int o_twin(Flags& v) { note("written", v); v.push_back(true); return 2; }

static std::string shown(const Obj& o) { return o.text(); }
static std::string shown(const std::string& s) { return s; }
static std::string shown(int i) { return std::to_string(i); }
static std::string shown(const std::vector<int>& v) { std::string s = "["; for (int i : v) s += std::to_string(i) + " "; return s + "]"; }
template <class T> static int seen(int which, const char* what, const T& v) { said = std::string(what) + ":"; for (const auto& e : v) said += shown(e) + ","; return which; }
static const Objs the_objs = {Obj("k0"), Obj("k1")};
static const Words the_words = {"w0", "w1"};
static const Rows the_rows = {{7}, {8, 9}};
Obj make_obj(int n) { return Obj(("o" + std::to_string(n)).c_str()); }
Objs make_objs() { return the_objs; }
const Objs& kept_objs() { return the_objs; }
Words make_words() { return the_words; }
const Words& kept_words() { return the_words; }
Rows make_introws() { return the_rows; }
const Rows& kept_introws() { return the_rows; }
int p_objlist(const Objs& v) { return seen(1, "vector", v); }
int p_objlist(std::initializer_list<Obj> v) { return seen(2, "list", v); }
int p_objspan(const Objs& v) { return seen(1, "vector", v); }
int p_objspan(std::span<const Obj> v) { return seen(2, "span", v); }
int p_words(const Words& v) { return seen(1, "vector", v); }
int p_words(std::initializer_list<std::string> v) { return seen(2, "list", v); }
int p_rows(const Rows& v) { return seen(1, "vector", v); }
int p_rows(std::initializer_list<std::vector<int>> v) { return seen(2, "list", v); }
int p_mixed(const Objs& v) { return seen(1, "vector", v); }
int p_mixed(std::initializer_list<int> v) { return seen(2, "list", v); }

}  // namespace ve
