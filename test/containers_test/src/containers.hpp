// A library whose functions take and return C++ containers in every position a
// wrapper reads or builds one, and types that only look like one. Every function
// writes down what it received (`record()`), so a test compares values.
#pragma once

#include <array>
#include <cstddef>
#include <deque>
#include <forward_list>
#include <functional>
#include <initializer_list>
#include <istream>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <stack>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace lib {

// ── The library's own containers: known by what they have ──────────────────

// A map, kept sorted; nothing of the standard library's names is in it.
template <class K, class V> class Table {
public:
    typedef K key_type;
    typedef V mapped_type;
    typedef std::pair<const K, V> value_type;
    typedef typename std::list<value_type>::const_iterator const_iterator;
    const_iterator begin() const { return items_.begin(); }
    const_iterator end() const { return items_.end(); }
    std::size_t size() const { return items_.size(); }
    std::pair<const_iterator, bool> insert(const value_type& v) {
        for (auto it = items_.begin(); it != items_.end(); ++it)
            if (it->first == v.first) return std::make_pair(const_iterator(it), false);
        items_.push_back(v);
        return std::make_pair(std::prev(items_.end()), true);
    }
private:
    std::list<value_type> items_;
};

// A set over a vector, with an iterator of its own.
class IdSet {
public:
    typedef int key_type;
    class const_iterator {
    public:
        typedef std::forward_iterator_tag iterator_category;
        typedef int value_type;
        typedef std::ptrdiff_t difference_type;
        typedef const int* pointer;
        typedef const int& reference;
        explicit const_iterator(const int* p) : p_(p) {}
        const int& operator*() const { return *p_; }
        const_iterator& operator++() { ++p_; return *this; }
        bool operator!=(const const_iterator& o) const { return p_ != o.p_; }
        bool operator==(const const_iterator& o) const { return p_ == o.p_; }
    private:
        const int* p_;
    };
    const_iterator begin() const { return const_iterator(ids_.data()); }
    const_iterator end() const { return const_iterator(ids_.data() + ids_.size()); }
    bool insert(int id);
    std::size_t count() const { return ids_.size(); }
private:
    std::vector<int> ids_;
};

// An optional: `has_value()` and `value()`, no `operator*`.
template <class T> class Maybe {
public:
    Maybe() : has_(false), v_() {}
    Maybe(T v) : has_(true), v_(std::move(v)) {}
    bool has_value() const { return has_; }
    const T& value() const { return v_; }
private:
    bool has_;
    T v_;
};

// ── Look-alikes ─────────────────────────────────────────────────────────────

class NoEnd {                       // a `begin`, no `end`
public:
    explicit NoEnd(int n) : v_(n, 1) {}
    const int* begin() const { return v_.data(); }
    int n() const { return static_cast<int>(v_.size()); }
private:
    std::vector<int> v_;
};

class Once {                        // an iterator that walks once
public:
    class iterator {
    public:
        typedef std::input_iterator_tag iterator_category;
        typedef int value_type;
        typedef std::ptrdiff_t difference_type;
        typedef const int* pointer;
        typedef const int& reference;
        explicit iterator(int at) : at_(at) {}
        const int& operator*() const { return at_; }
        iterator& operator++() { ++at_; return *this; }
        bool operator!=(const iterator& o) const { return at_ != o.at_; }
        bool operator==(const iterator& o) const { return at_ == o.at_; }
    private:
        int at_;
    };
    explicit Once(int n) : keep_(n, 0) {}
    iterator begin() const { return iterator(0); }
    iterator end() const { return iterator(static_cast<int>(keep_.size())); }
private:
    std::vector<int> keep_;
};

class Scene {                       // a range, and more than its elements
public:
    explicit Scene(std::string title) : title_(std::move(title)), ids_{1, 2, 3} {}
    const int* begin() const { return ids_.data(); }
    const int* end() const { return ids_.data() + ids_.size(); }
    const std::string& title() const { return title_; }
private:
    std::string title_;
    std::vector<int> ids_;
};
NoEnd make_no_end(int n);
Once make_once(int n);
Scene make_scene(const std::string& title);
int scene_ids(const Scene& s);
std::stack<int> make_stack(int n);
int stack_top(const std::stack<int>& s);

// ── Elements ────────────────────────────────────────────────────────────────

enum class Color : int { Red, Green = 5, Blue = -2 };
struct Pt { long x; double y; };

// Every one made and ended is counted, and knows where it is.
class Tag {
public:
    explicit Tag(int n);
    Tag(const Tag& o);
    Tag(Tag&& o) noexcept;
    Tag& operator=(const Tag& o);
    ~Tag();
    int n() const;
    bool in_place() const;
private:
    int n_;
    const Tag* self_;
};
long live_tags();
Tag make_tag(int n);
int tag_n(const Tag& t);
bool tag_in_place(const Tag& t);

// ── What a function received ────────────────────────────────────────────────
std::string record();

// Maps
std::map<std::string, int> make_ages();
const std::map<std::string, int>& kept_ages();
int take_ages(const std::map<std::string, int>& m);
int take_ages_value(std::map<std::string, int> m);
int take_ages_rvalue(std::map<std::string, int>&& m);
void grow_ages(std::map<std::string, int>& m);
int quiet_ages(const std::map<std::string, int>& m) noexcept;
std::unordered_map<int, std::string> make_names(int n);
int take_names(const std::unordered_map<int, std::string>& m);
std::map<Color, double> make_weights();
double take_weights(const std::map<Color, double>& m);
std::map<std::string, std::vector<int>> make_scores();
int take_scores(const std::map<std::string, std::vector<int>>& m);
std::map<std::string, std::map<int, std::vector<std::string>>> make_deep();
int take_deep(const std::map<std::string, std::map<int, std::vector<std::string>>>& m);
std::multimap<int, std::string> make_multi();
int take_multi(const std::multimap<int, std::string>& m);
void grow_multi(std::multimap<int, std::string>& m);
long long sum_large(const std::map<int, long long>& m);
std::map<int, long long> make_large(int n);
Table<std::string, int> make_table();
int take_table(const Table<std::string, int>& t);

// Sets
std::set<std::string> make_words();
const std::set<std::string>& kept_words();
int take_words(const std::set<std::string>& s);
void grow_words(std::set<std::string>& s);
std::unordered_set<int> make_bag(int n);
int take_bag(std::unordered_set<int> s);
std::multiset<int> make_counts();
int take_counts(const std::multiset<int>& s);
// Two strings are one here where only their case differs.
struct NoCase { bool operator()(const std::string& a, const std::string& b) const; };
std::set<std::string, NoCase> make_titles();
int take_titles(const std::set<std::string, NoCase>& s);
IdSet make_ids(int n);
int take_ids(const IdSet& s);

// Sequences
std::deque<int> make_queue(int n);
int take_queue(const std::deque<int>& q);
void grow_queue(std::deque<int>& q);
std::list<std::string> make_lines();
int take_lines(const std::list<std::string>& l);
std::forward_list<double> make_chain();
double take_chain(const std::forward_list<double>& l);
std::vector<Color> make_colors();
int take_colors(const std::vector<Color>& v);
void turn_colors(std::vector<Color>& v);
std::vector<std::pair<std::string, int>> make_pairs();
int take_pairs(const std::vector<std::pair<std::string, int>>& v);
std::vector<std::tuple<int, std::string, double>> make_triples();
int take_triples(const std::vector<std::tuple<int, std::string, double>>& v);
std::pair<int, double> lone_pair();

// Classes
std::vector<Tag> make_tags(int n);
const std::vector<Tag>& kept_tags();
int take_tags(const std::vector<Tag>& v);
int take_tags_value(std::vector<Tag> v);
void grow_tags(std::vector<Tag>& v);
int throw_tags(const std::vector<Tag>& v);
std::vector<Tag> throw_making(int n);
std::map<std::string, Tag> make_tag_map();
int take_tag_map(const std::map<std::string, Tag>& m);
std::vector<std::shared_ptr<Pt>> make_points(int n);
double take_points(const std::vector<std::shared_ptr<Pt>>& v);

// Optionals and variants
std::optional<int> maybe_int(int n);
int take_maybe_int(std::optional<int> v);
int take_maybe_int_ref(const std::optional<int>& v);
std::optional<std::string> maybe_text(int n);
int take_maybe_text(const std::optional<std::string>& v);
int take_maybe_text_value(std::optional<std::string> v);
void set_maybe_text(std::optional<std::string>& v);
std::optional<Tag> maybe_tag(int n);
int take_maybe_tag(const std::optional<Tag>& v);
std::optional<std::vector<int>> maybe_list(int n);
int take_maybe_list(const std::optional<std::vector<int>>& v);
Maybe<double> maybe_own(int n);
double take_maybe_own(const Maybe<double>& v);
typedef std::variant<int, std::string, Tag> Any3;
Any3 make_any(int which);
const Any3& kept_any();
int take_any(const Any3& v);
int take_any_value(Any3 v);
typedef std::variant<int, double> Num;       // plain data: C++ copies it by its bytes
Num make_num(int which);
double take_num(Num v);
double take_num_ref(const Num& v);
void set_num(Num& v);
std::vector<std::variant<std::monostate, long, double, std::string>> make_cells();
int take_cells(const std::vector<std::variant<std::monostate, long, double, std::string>>& v);

// Lists of initial values that hold pairs
int take_pair_list(std::initializer_list<std::pair<std::string, int>> l);
int take_tuple_list(std::initializer_list<std::tuple<int, std::string>> l);

// Overloads: what a call reached before a container took Julia values, it reaches still.
int pick(const std::map<std::string, int>& m);
int pick(const std::map<std::string, double>& m);
int pick(const std::set<int>& s);
int pick(const std::vector<int>& v);
int pick(const std::deque<int>& v);
int pick(const std::string& s);
int pick(double d);
int choose(const std::optional<int>& v);
int choose(int v);
int choose(const char* v);
int reads(const std::map<int, int>& m);
int reads(std::map<int, int>& m);
int only(const std::deque<double>& d);
int only(const double* p);

// Every kind of place at once: two containers a function writes, and one it returns.
std::map<std::string, int> split(const std::vector<int>& v, std::set<int>& odd, std::deque<int>& even);

// A container and a stream in one call.
int print_ages(const std::map<std::string, int>& m, std::ostream& out);       // throws after writing where a key is "boom"
int read_into(const std::deque<int>& skip, std::istream& in, std::set<int>& into, std::ostream& log);
// ...and at one position of two functions.
int feed(const std::deque<char>& bytes);
int feed(std::istream& in);

// A function that throws
int always_throws(const std::map<std::string, int>& m);

}  // namespace lib
