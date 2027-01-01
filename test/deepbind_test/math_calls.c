// Calls into the C library's math, which a program in C gets from libm.so.6.
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

int db_next(void);

static uint64_t fold(uint64_t h, double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof u);
    return (h ^ u) * 1099511628211ull;
}

// The bits of every result over 100,000 inputs in one number: two math
// libraries that round one of them differently give two sums.
uint64_t dm_sum(void) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 1; i <= 100000; i++) {
        float x = (float) i * 0.00026f;
        h = fold(h, expf(-x));
        h = fold(h, tanhf(x));
        h = fold(h, powf(x, 1.7f));
        h = fold(h, pow(x, 1.7));
    }
    return h;
}
float dm_expf(float x) { return expf(x); }
double dm_pow(double x, double y) { return pow(x, y); }
int dm_exp_errno(double x) { errno = 0; volatile double r = exp(x); (void) r; return errno; }
int dm_log_errno(double x) { errno = 0; volatile double r = log(x); (void) r; return errno; }

double dm_apply(double (*f)(double), double x) { return f(x) + 1.0; }
int dm_next(void) { return db_next(); }
