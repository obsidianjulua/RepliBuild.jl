#include "rn.hpp"

namespace rn {

int Point::made = 7;
double Point::sum() const { return x + y; }
Point Point::scaled(double by) const { return {x * by, y * by}; }
Point Point::operator+(const Point& o) const { return {x + o.x, y + o.y}; }
int Point::dims() { return kSides; }
double total(const std::vector<Point>& ps) { double t = 0; for (const Point& p : ps) t += p.sum(); return t; }
std::vector<Point>& kept_points() { static std::vector<Point> v{{1, 2}}; return v; }

Mode next(Mode m) { return m == Mode::Off ? Mode::Fast : Mode::Off; }
int mode_value(Mode m) { return static_cast<int>(m); }

int Engine::alive = 0;
Engine::Engine(int power) : power_(power) { ++alive; }
Engine::~Engine() { --alive; }
int Engine::power() const { return power_; }
void Engine::set_label(const std::string& s) { label_ = s; }
std::string Engine::label() const { return label_; }
Engine::Part Engine::part() const { return {power_}; }
int Engine::Part::twice() const { return 2 * id; }
Rated::~Rated() {}
int Rated::stars() const { return 4; }
Turbo::Turbo(int power) : Engine(power) {}
Turbo::~Turbo() {}
int Turbo::power() const { return 10 * Engine::power(); }
int engines_alive() { return Engine::alive; }
int ask(const Engine& e) { return e.power(); }

template class Grid<int, 4>;
Grid<int, 4> ramp() { Grid<int, 4> g(0); for (int i = 0; i < 4; ++i) g.put(i, i); return g; }
int grid_total(const Grid<int, 4>& g) { int t = 0; for (int i = 0; i < 4; ++i) t += g.at(i); return t; }

int visit(const Visit& f) { Item i{5}; f(i); return i.n; }
int take(const Take& f) { Item i{6}; f(std::move(i)); return i.n; }

int link_sum(const Link* l) { int t = 0; for (; l; l = l->next) t += l->value; return t; }

int Int16::spread() const { return hi - lo; }
Int16 widen(int v) { return {v, 3 * v}; }

}  // namespace rn
