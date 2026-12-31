/* Exports `sn_last` and `sn_count`; statics of the other two files' names. */
#define PRIVATE __attribute__((noinline)) static

double sn_last(double v, double w) { return v - w; }
int sn_count(int a, int b) { return 10 * a + b; }

PRIVATE long sn_first(const char *s, long k) { return s[0] * k; }
PRIVATE float sn_middle(float v) { return v * 4; }
long sn_use_third(const char *s, float v) { return sn_first(s, 2) + (long)sn_middle(v); }
