#include "scene.h"

namespace gu {

Stage::Stage(int n) : n_(n) {}
int Stage::total_area(const Rect &r, int times) const { return n_ * times * r.scaled(1, 0); }
Label Stage::title() const { return Label("scene"); }

int label_chars(Label l) { return l.size(); }

int square_area(int side) { return Rect(side, side).scaled(1, 0); }

Abc::Abc(double x) : x_(x) {}
Abc::~Abc() {}
double Abc::get() const { return 2 * x_; }

long cell_thrice(Cell c) { return cell_twice(c) + c.get(); }

int table_answer() { return kAnswerTable[0] + kAnswerTable[1] + kAnswerTable[2]; }

}  // namespace gu
