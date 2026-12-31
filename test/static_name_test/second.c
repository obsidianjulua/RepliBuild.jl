/* Exports `sn_middle`, between the two files that have a static of the name. */
#define PRIVATE __attribute__((noinline)) static

double sn_middle(double v) { return v / 2; }

PRIVATE int sn_first(int x) { return x * 3; }
PRIVATE int sn_store(int x) { return x + 7; }
PRIVATE int sn_last(int x) { return x - 1; }
int sn_use_second(int x) { return sn_first(x) + sn_store(x) + sn_last(x); }
