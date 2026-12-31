/* Exports `sn_first` and `sn_store`; its statics carry names other files export. */
#define PRIVATE __attribute__((noinline)) static

double sn_first(double v, int n, double w) { return v * n + w; }   /* static in second.c and third.c */
void sn_store(double *out, double v) { *out = v / 2; }             /* returns nothing; static in second.c returns int */

PRIVATE int sn_last(const char *s, int n) { return s[n]; }         /* exported by third.c */
PRIVATE long sn_middle(long a, long b, long c) { return a + b * c; } /* exported by second.c */
PRIVATE void sn_count(double *out) { *out += 1; }                  /* returns nothing; third.c's returns int */
long sn_use_first(const char *s, long k) {
    double d = k;
    sn_count(&d);
    return sn_last(s, 1) + sn_middle(k, k, k) + (long)d;
}
