#ifndef GU_SCENE_H
#define GU_SCENE_H

#include "shapes.h"
#include "table.h"

namespace gu {

class Stage {
public:
    explicit Stage(int n);
    Stage(int n, int m) : n_(n + m) {}
    int count() const { return n_; }
    /* Out of line, with a default. */
    int total_area(const Rect &r, int times = 2) const;
    /* A class of shapes, returned by value: held and ended here too. */
    Label title() const;

private:
    int n_;
};

/* A class of shapes taken by value here. */
int label_chars(Label l);

/* Uses shapes' Rect, so this library's debug info describes Rect as well. */
int square_area(int side);

/* shapes' Acc's twin: a heap row with the same parameters (get() doubles). */
class Abc {
public:
    explicit Abc(double x);
    ~Abc();
    double get() const;

private:
    double x_;
};

/* Takes shapes' Cell by value. */
long cell_thrice(Cell c);

/* Reads table's constants: 42. */
int table_answer();

}  // namespace gu

#endif
