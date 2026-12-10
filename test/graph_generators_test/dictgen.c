/* A stand-in for a dictionary generator: gg_dictgen <name> <n> <out.c> <out.mod> [dep.mod]
   writes a C source defining <name>_dict() and a side file holding its value,
   which is GG_DICT_SEED + n, plus the value read from dep.mod when one is given. */
#include <stdio.h>
#include <stdlib.h>
#include "gg_dictcfg.h"

#ifdef GG_BREAK
#error gg_dictgen is broken on purpose
#endif

int main(int argc, char **argv) {
    int value, dep = 0;
    FILE *f;
    if (argc < 5)
        return 2;
    value = GG_DICT_SEED + atoi(argv[2]);
    if (argc > 5) {
        if (!(f = fopen(argv[5], "r")) || fscanf(f, "%d", &dep) != 1)
            return 3;
        fclose(f);
    }
    value += dep;
    if (!(f = fopen(argv[3], "w")))
        return 4;
    fprintf(f, "int %s_dict(void) { return %d; }\n", argv[1], value);
    if (fclose(f) != 0)
        return 4;
    if (!(f = fopen(argv[4], "w")))
        return 5;
    fprintf(f, "%d\n", value);
    return fclose(f) != 0;
}
