#include "tnt/tnt.hpp"

int tnt::version() { return 7; }
double tnt::box_read(const Box<double>* b) { return b->v; }
