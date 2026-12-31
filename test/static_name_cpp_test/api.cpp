// The exported functions; other.cpp and tail.c have a file-local one of each name.
double sx_half(double v) { return v / 2; }
double sx_quarter(double v) { return v / 4; }
extern "C" double sx_linked(double v) { return v * 3; }
extern "C" double sx_member(double v) { return v / 8; }
extern "C" double sx_scale(double v, int n, double w);
double sx_all(double v) { return sx_half(v) + sx_quarter(v) + sx_linked(v) + sx_scale(v, 1, 0); }
