#pragma once
/* A type of each kind a recipe can name with [wrap.rename_types]
   (test_type_renames_live.jl). Every function returns what says it was given
   the object it was called with. */
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace rn {

// A plain record, by value, in a vector, and with member functions.
struct Point {
    double x, y;
    double sum() const;
    Point scaled(double by) const;
    Point operator+(const Point& o) const;
    static int dims();
    static int made;
    enum { kSides = 2 };
};
double total(const std::vector<Point>& ps);
std::vector<Point>& kept_points();

enum class Mode : int { Off = 0, Fast = 3 };
Mode next(Mode m);
int mode_value(Mode m);

// A class made with `new`, a class derived from it, and one declared in it.
class Engine {
public:
    explicit Engine(int power);
    virtual ~Engine();
    virtual int power() const;
    void set_label(const std::string& s);
    std::string label() const;
    struct Part { int id; int twice() const; };
    Part part() const;
    static int alive;
private:
    int power_;
    std::string label_;
};
// Its second base is the renamed one, so the wrapper has a helper to reach it.
class Rated {
public:
    virtual ~Rated();
    virtual int stars() const;
};
class Turbo : public Rated, public Engine {
public:
    explicit Turbo(int power);
    ~Turbo() override;
    int power() const override;
};
int ask(const Engine& e);
int engines_alive();

// A class template's instance.
template <class T, int N>
class Grid {
public:
    explicit Grid(T v) { for (T& c : cells_) c = v; }
    T at(int i) const { return cells_[i]; }
    void put(int i, T v) { cells_[i] = v; }
private:
    T cells_[N];
};
Grid<int, 4> ramp();
int grid_total(const Grid<int, 4>& g);

// Two C++ types whose Julia name is one.
struct Item { int n; };
using Visit = std::function<void(Item&)>;
using Take = std::function<void(Item&&)>;
int visit(const Visit& f);
int take(const Take& f);

// Pointers to itself and to a class that is only declared here.
class Hidden;
struct Link { Link* next; Hidden* owner; int value; };
int link_sum(const Link* l);

// Named like a type Julia has.
struct Int16 { int lo, hi; int spread() const; };
Int16 widen(int v);

}  // namespace rn
