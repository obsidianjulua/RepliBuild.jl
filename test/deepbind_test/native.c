// The same library, called from C.
#include <inttypes.h>
#include <stdio.h>
#include <stdint.h>
uint64_t dm_sum(void);
int dm_exp_errno(double);
int dm_log_errno(double);
int main(void) {
    printf("%" PRIu64 " %d %d\n", dm_sum(), dm_exp_errno(1e4), dm_log_errno(-1.0));
    return 0;
}
