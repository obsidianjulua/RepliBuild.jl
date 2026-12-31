#include <stdio.h>
#include <time.h>
#include "features.h"
#include "time.h"
#include "is/api.h"

int is_features(void) { return kFeature_A | kFeature_B; }
int is_ticks(void) { return IS_TICKS; }

/* The system's <time.h>: its struct tm and functions. */
int is_leap_day(int year) {
    struct tm t = {0};
    t.tm_year = year - 1900;
    t.tm_mon = 1;
    t.tm_mday = 29;
    t.tm_hour = 12;
    (void)timegm(&t);
    return t.tm_mon == 1 && t.tm_mday == 29;
}
