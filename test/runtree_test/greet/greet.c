#define _GNU_SOURCE
#include "greet.h"
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char dir[PATH_MAX] = "";
static char greeting[256] = "";

__attribute__((constructor)) static void greet_load(void) {
    Dl_info info;
    char real[PATH_MAX];
    if (!dladdr((void *)greet_load, &info) || !info.dli_fname || !realpath(info.dli_fname, real))
        return;
    char *slash = strrchr(real, '/');
    if (!slash)
        return;
    *slash = '\0';
    snprintf(dir, sizeof dir, "%s", real);
    char path[PATH_MAX + 64];
    snprintf(path, sizeof path, "%s/../share/greet/greeting.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    if (fgets(greeting, sizeof greeting, f)) {
        size_t n = strlen(greeting);
        if (n > 0 && greeting[n - 1] == '\n')
            greeting[n - 1] = '\0';
    }
    fclose(f);
}

const char *greet_text(void) { return greeting; }
const char *greet_dir(void) { return dir; }

int greet_plug(void) {
    char path[PATH_MAX + 16];
    snprintf(path, sizeof path, "%s/libplug.so", dir);
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h)
        return -1;
    int (*bump)(void) = (int (*)(void))dlsym(h, "plug_bump");
    int r = bump ? bump() : -1;
    dlclose(h);
    return r;
}
