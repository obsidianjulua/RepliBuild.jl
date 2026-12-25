// A library whose records hold what C++ code does: containers, strings, smart
// pointers, atomics, plain data and each other. Every member can be set and read back
// on this side (`describe`), so what Julia reads is compared with what C++ set, and what
// Julia wrote with what C++ then has.
#pragma once
#include <atomic>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace lib {

enum class Mode : unsigned char { Off = 0, On = 3, Auto = 7 };
struct Vec3 { float x, y, z; };

// Counted: every one made is ended once. A copy of one named "boom" throws.
class Part {
public:
    Part(int id, const std::string& name);
    Part(const Part& o);
    Part(Part&& o) noexcept;
    Part& operator=(const Part& o);
    Part& operator=(Part&& o) noexcept;
    ~Part();
    int id() const;
    std::string name() const;
    int number;
    std::string label;
};
long made();        // constructions so far
long ended();       // destructions so far
Part make_part(int id, const std::string& name);
int part_id(const Part& p);

// Three deep by value.
struct Inner { std::string text; std::vector<int> codes; int depth; };
struct Middle { int k; Inner inner; std::map<std::string, std::vector<int> > table; };

// A record a function returns by value: copyable, and held by Julia.
struct Record {
    int id;
    double weight;
    bool on;
    Mode mode;
    Vec3 at;
    int grid[3];
    char tag[8];
    unsigned char raw[4];
    int* where;
    std::string name;
    std::vector<int> numbers;
    std::vector<Part> parts;
    std::vector<std::string> words;
    std::map<std::string, int> attrs;
    std::unordered_map<int, double> weights;
    std::set<int> ids;
    std::list<int> chain;
    std::optional<std::string> note;
    std::optional<int> level;
    std::variant<int, std::string> value;
    std::shared_ptr<Part> shared;
    Middle middle;
    std::function<int(int)> hook;
    std::wstring wide;
};
Record make_record();
Record empty_record();
std::string describe(const Record& r);
void change(Record& r);                     // as another part of the library would

struct Special : Record { std::vector<double> extra; };
Special* the_special();
std::string special_extra();

// The library's own of each: known by what they have.
class Bag {
public:
    void push_back(int v) { items_.push_back(v); }
    const int* begin() const { return items_.data(); }
    const int* end() const { return items_.data() + items_.size(); }
private:
    std::vector<int> items_;
};
class Gauge {                                // a cell, whose store has a limit
public:
    double load() const { return v_; }
    void store(double v);
private:
    double v_ = 0;
    std::mutex m_;
};
template <class T> class Handle {            // a smart pointer
public:
    explicit Handle(T* p = nullptr) : p_(p) {}
    Handle(const Handle& o) : p_(o.p_) {}
    ~Handle() {}
    T* operator->() const { return p_; }
private:
    T* p_;
};
struct Impl;                                 // defined in members.cpp alone

// One that lives in the library: not copyable, not movable.
class Job {
public:
    Job();
    ~Job();
    explicit Job(int n);
    int number;
    std::atomic<int> count;
    std::atomic<bool> ready;
    std::atomic<Mode> mode;
    std::atomic<Part*> current;
    Gauge gauge;
    std::unique_ptr<Part> owned;
    std::shared_ptr<Part> shared;
    std::unique_ptr<Impl> impl;
    Handle<Part> handle;
    std::vector<std::unique_ptr<Part> > many;
    Bag bag;
    std::vector<bool> bits;
    std::mutex lock;
    Record record;
};
Job* the_job();
std::string describe_job(const Job& j);
void give_job_a_part(Job& j);

// What nobody may write.
struct Fixed {
    const int serial;
    const std::string title;
    const std::vector<int> codes;
    int& target;
    int* const slot;
    const char* text;
    std::vector<int> open;
};
Fixed* the_fixed();
int fixed_target();
struct HoldsFixed { struct Pair { const int a; int b; } pair; int c; std::string s; };
HoldsFixed* the_holds_fixed();

// Objects held by value inside another, which C++ hands on by their address.
struct Assembly {
    int k;
    Part main;
    Part spares[2];
    Part& chosen;                           // spares[1]
    const Part& fixed;                      // main
    int& counter;                           // k
    std::string title;
    std::vector<int> codes;
    std::atomic<int> ticks;
    int grid[2][3];
    char tag[4];
    Record record;
};
Assembly* the_assembly();
int part_number(const Part* p);
void append_to(std::string& s, const char* more);
int text_length(const std::string& s);
int tick(std::atomic<int>& t);

// Not laid out as Julia fields.
#pragma pack(push, 1)
struct Packed { char c; int n; std::string s; Vec3 v; std::vector<int> ns; Mode m; };
#pragma pack(pop)
Packed* the_packed();
std::string describe_packed();
struct Bits { unsigned low : 3; unsigned high : 5; int n; std::vector<int> ns; };
Bits* the_bits();
std::string describe_bits();

// Plain data alone, all of it.
struct Plain { int a; Vec3 v; Mode m; char name[16]; };
Plain* the_plain();
std::string describe_plain();

// Made and ended by functions of the library: an owning type in a wrapper.
class Widget {
public:
    Widget();
    ~Widget();
    int size() const;
    int n;
    std::string title;
    std::map<std::string, int> sizes;
};
std::string describe_widget(const Widget* w);

}  // namespace lib

lib::Widget* create_widget();
void destroy_widget(lib::Widget* w);
