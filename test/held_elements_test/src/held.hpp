// Containers read where they are, and containers made in Julia that a function keeps.
#pragma once

#include <cstddef>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace held {

struct Pt { int x; int y; };                 // plain data
enum class Mode : unsigned char { Off, On, Auto };

// Not plain data: counted, and `where` is its own address, wrong in a copy of its bytes.
struct Part {
    Part();
    explicit Part(int id);
    Part(const Part& o);
    Part& operator=(const Part& o);
    ~Part();
    bool in_place() const;
    int id;
    std::vector<int> scores;
    const Part* where;
};
long live_parts() noexcept;
int id_of(const Part& p);

// A library's own array and one whose elements nobody may change.
class Bag {
public:
    Bag() {}
    const int* begin() const { return items_.data(); }
    const int* end() const { return items_.data() + items_.size(); }
    const int* data() const { return items_.data(); }
    int* data() { return items_.data(); }
    std::size_t size() const { return items_.size(); }
    void push_back(int x) { items_.push_back(x); }
private:
    std::vector<int> items_;
};
class Sealed {
public:
    Sealed() {}
    const int* begin() const { return items_.data(); }
    const int* end() const { return items_.data() + items_.size(); }
    const int* data() const { return items_.data(); }
    std::size_t size() const { return items_.size(); }
    void push_back(int x) { items_.push_back(x); }
private:
    std::vector<int> items_;
};
// `data()` is its first block alone: elements in two blocks, and no array.
class Split {
public:
    Split() : n_(0) {}
    Split(const Split& o) : n_(0) { for (std::size_t i = 0; i < o.n_; ++i) push_back(*(o.begin() + static_cast<std::ptrdiff_t>(i))); }
    ~Split() { n_ = 0; }
    struct iterator {
        typedef std::random_access_iterator_tag iterator_category;
        const Split* s; std::size_t i;
        const int& operator*() const { return i < 2 ? s->a_[i] : s->b_[i - 2]; }
        iterator& operator++() { ++i; return *this; }
        iterator operator+(std::ptrdiff_t k) const { return iterator{s, i + static_cast<std::size_t>(k)}; }
        bool operator!=(const iterator& o) const { return i != o.i; }
    };
    iterator begin() const { return iterator{this, 0}; }
    iterator end() const { return iterator{this, n_}; }
    const int* data() const { return a_; }
    std::size_t size() const { return n_; }
    void push_back(int x) { (n_ < 2 ? a_[n_] : b_[n_ - 2]) = x; ++n_; }
private:
    int a_[2]; int gap_; int b_[8]; std::size_t n_;
};

struct NoCase { bool operator()(const std::string& a, const std::string& b) const; };

struct Model {
    int id;
    std::vector<int> numbers;
    std::vector<Pt> points;
    std::vector<Mode> modes;
    std::vector<std::vector<int> > rows;
    std::vector<Part> parts;
    std::vector<std::vector<Part> > groups;
    std::vector<std::shared_ptr<Part> > shared;
    std::vector<std::string> words;
    std::set<int> ids;
    std::map<std::string, int> attrs;
    std::map<std::string, std::vector<int> > tables;
    std::map<int, Part> by_id;
    std::unordered_map<int, double> weights;
    std::multimap<int, std::string> notes;
    std::list<std::vector<int> > chain;
    std::deque<double> queue;
    std::optional<int> level;
    Bag bag;
    const std::vector<int> fixed;
    Model();
    std::vector<int>& numbers_ref();
    const std::vector<int>& numbers_const() const;
    std::vector<int>* numbers_at();
    const std::map<std::string, int>& attrs_const() const noexcept;
    std::list<std::vector<int> >& chain_ref();
};
Model& the_model();
Model make_model();

// By value.
std::vector<int> iota(int n);
std::vector<Part> parts(int n);
std::set<std::string> names();
std::map<std::string, int> ages();
std::set<std::string, NoCase> loose();
Bag bag_of(int n);
Sealed sealed_of(int n);
Split split_of(int n);

// What changes a container the caller has a view of.
void grow(std::vector<int>& v, int n);       // n more, so the elements move
void shrink(std::vector<int>& v, int n);     // to n, and its memory is given back
void drop_row(Model& m);
void erase_table(Model& m, const std::string& key);
void pop_chain(Model& m);

// Every way a container is taken.
long sum(const std::vector<int>& v);
long sum_value(std::vector<int> v);
long sum_at(const std::vector<int>* v);
void append(std::vector<int>& v, int x);
std::size_t bump(std::map<std::string, int>& m);
long bag_sum(const Bag& b);
long bag_value(Bag b);
void bag_add(Bag& b, int x);
long part_ids(const std::vector<Part>& v);
long group_ids(const std::vector<std::vector<Part> >& v);

// Told apart by what the vector holds, or by how it is taken.
int which(const std::vector<int>& v);
int which(const std::vector<double>& v);

// Keeps the address of what it is given, and reads it later.
void keep(const std::vector<int>& v);
void keep_map(std::map<std::string, int>* m);
long kept_sum();
void kept_append(int x);
void forget();

}  // namespace held
