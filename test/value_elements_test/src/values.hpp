// Containers whose elements have no address: going through one gives values.
#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace ve {

typedef std::vector<bool> Flags;

// ── The library's own, which keep bits or packed numbers ───────────────────

// Bits, given through a stand-in that points into the object. Counts what is alive.
class BitSet {
public:
    class Ref {                                       // converts to bool, and is none
        const BitSet* b; std::size_t i;
    public:
        Ref(const BitSet* b_, std::size_t i_) : b(b_), i(i_) {}
        operator bool() const { return (b->words[i / 64] >> (i % 64)) & 1; }
    };
    class Iter {
        const BitSet* b; std::size_t i;
    public:
        typedef std::input_iterator_tag iterator_category;    // C++ allows it no more: it gives no reference
        typedef bool value_type;
        typedef std::ptrdiff_t difference_type;
        typedef const bool* pointer;
        typedef Ref reference;
        Iter(const BitSet* b_, std::size_t i_) : b(b_), i(i_) {}
        Ref operator*() const { return Ref(b, i); }
        Iter& operator++() { ++i; return *this; }
        bool operator!=(const Iter& o) const { return i != o.i; }
    };
    BitSet() : n(0) { ++live; }
    BitSet(const BitSet& o) : words(o.words), n(o.n) { ++live; }
    BitSet(BitSet&& o) : words(static_cast<std::vector<std::uint64_t>&&>(o.words)), n(o.n) { o.n = 0; ++live; }
    BitSet& operator=(const BitSet&) = default;
    ~BitSet() { --live; }
    void push_back(bool v) {
        if (n % 64 == 0) words.push_back(0);
        if (v) words[n / 64] |= std::uint64_t(1) << (n % 64);
        ++n;
    }
    std::size_t size() const { return n; }
    Iter begin() const { return Iter(this, 0); }
    Iter end() const { return Iter(this, n); }
    static int live;
private:
    std::vector<std::uint64_t> words;
    std::size_t n;
};

// A set of small numbers, kept as bits and given in order.
class Members {
public:
    typedef int key_type;
    typedef int value_type;
    class Iter {
        const Members* m; int i;
        void skip() { while (i < 256 && !m->has(i)) ++i; }
    public:
        Iter(const Members* m_, int i_) : m(m_), i(i_) { skip(); }
        int operator*() const { return i; }
        Iter& operator++() { ++i; skip(); return *this; }
        bool operator!=(const Iter& o) const { return i != o.i; }
    };
    Members() : bits(4), n(0) {}
    bool has(int i) const { return (bits[i / 64] >> (i % 64)) & 1; }
    void insert(int i) {
        if (i < 0 || i >= 256) throw i;
        if (!has(i)) { bits[i / 64] |= std::uint64_t(1) << (i % 64); ++n; }
    }
    std::size_t size() const { return n; }
    Iter begin() const { return Iter(this, 0); }
    Iter end() const { return Iter(this, 256); }
private:
    std::vector<std::uint64_t> bits;
    std::size_t n;
};

// ── What only looks like one ───────────────────────────────────────────────

// Gives references: an ordinary sequence.
class Plain {
    std::deque<bool> d;
public:
    typedef std::deque<bool>::const_iterator const_iterator;
    void push_back(bool v) { d.push_back(v); }
    std::size_t size() const { return d.size(); }
    const_iterator begin() const { return d.begin(); }
    const_iterator end() const { return d.end(); }
};

// Gives values, and cannot be made from them: it computes what it gives.
class Countdown {
    std::vector<int> from;
public:
    class Iter {
        int i;
    public:
        typedef int value_type;
        explicit Iter(int i_) : i(i_) {}
        int operator*() const { return i; }
        Iter& operator++() { --i; return *this; }
        bool operator!=(const Iter& o) const { return i != o.i; }
    };
    explicit Countdown(int n) : from(1, n) {}
    std::size_t size() const { return from[0]; }
    Iter begin() const { return Iter(from[0]); }
    Iter end() const { return Iter(0); }
};

// Takes values and keeps others: what is built is asked, and refused.
class Latch {
    std::vector<int> v;
public:
    class Iter {
        const int* p;
    public:
        typedef int value_type;
        explicit Iter(const int* p_) : p(p_) {}
        int operator*() const { return *p; }
        Iter& operator++() { ++p; return *this; }
        bool operator!=(const Iter& o) const { return p != o.p; }
    };
    void push_back(int x) { v.push_back(x < 0 ? 0 : x); }
    std::size_t size() const { return v.size(); }
    Iter begin() const { return Iter(v.data()); }
    Iter end() const { return Iter(v.data() + v.size()); }
};

// ── Every position ─────────────────────────────────────────────────────────

std::string record();                         // what the last function was given
int live_bitsets();

int take(const Flags& v);
int take_value(Flags v);
int take_rvalue(Flags&& v);
int quiet(const Flags& v) noexcept;
Flags make(int n);                            // element i is pattern(i)
const Flags& kept();
Flags& library_flags();                       // the library's own, to change
void set_kept(const Flags& v);
void flip(Flags& v);                          // turns each over and adds one more
void clear(Flags& v);
Flags flip_and_count(Flags& v);               // ...and returns what it was
void flip_then_throw(Flags& v);
void two_out(Flags& a, Flags& b);
void keep(const Flags& v);                    // keeps the address
int kept_count();

int take_rows(const std::vector<Flags>& v);
std::vector<Flags> make_rows();
int take_named(const std::map<int, Flags>& m);
std::map<int, Flags> make_named();
int take_maybe(const std::optional<Flags>& m);
std::optional<Flags> make_maybe(bool some);

int take_bitset(const BitSet& b);
int take_bitset_value(BitSet b);
BitSet make_bitset(int n);
void flip_bitset(BitSet& b);
int take_members(const Members& m);
Members make_members();
int take_plain(const Plain& p);
Plain make_plain();
int take_countdown(const Countdown& c);
Countdown make_countdown(int n);
int take_latch(const Latch& l);

struct Holder {
    int id = 7;
    Flags flags = Flags{true, false, true};
    std::vector<Flags> rows;
    int after = 9;
    Holder();
    std::string shown() const;
};
Holder* new_holder();
void delete_holder(Holder* h);

// ── Overloads ──────────────────────────────────────────────────────────────

int o_int(Flags v);
int o_int(std::vector<int> v);
int o_char(const Flags& v);
int o_char(const std::vector<char>& v);
int o_uchar(const Flags& v);
int o_uchar(const std::vector<unsigned char>& v);
int o_ptr(const Flags& v);
int o_ptr(const bool* p);
int o_list(const Flags& v);
int o_list(std::initializer_list<bool> v);
int o_span(const Flags& v);
int o_span(std::span<const bool> v);
int o_deque(const Flags& v);
int o_deque(const std::deque<bool>& v);
int o_num(const Flags& v);
int o_num(int n);
int o_num(const std::string& s);
int o_void(const Flags& v);
int o_void(const void* p);
int o_twin(const Flags& v);
int o_twin(Flags& v);

// The same choice, of a list or a view beside a std::vector of anything else.
class Obj {                                   // no plain data: copied and ended by its own functions
    std::string name;
public:
    explicit Obj(const char* n) : name(n) {}
    Obj(const Obj& o) : name(o.name) {}
    ~Obj() {}
    const std::string& text() const { return name; }
};
Obj make_obj(int n);
typedef std::vector<Obj> Objs;
typedef std::vector<std::string> Words;
typedef std::vector<std::vector<int>> Rows;
Objs make_objs();
const Objs& kept_objs();
Words make_words();
const Words& kept_words();
Rows make_introws();
const Rows& kept_introws();
int p_objlist(const Objs& v);
int p_objlist(std::initializer_list<Obj> v);
int p_objspan(const Objs& v);
int p_objspan(std::span<const Obj> v);
int p_words(const Words& v);
int p_words(std::initializer_list<std::string> v);
int p_rows(const Rows& v);
int p_rows(std::initializer_list<std::vector<int>> v);
int p_mixed(const Objs& v);
int p_mixed(std::initializer_list<int> v);

}  // namespace ve
