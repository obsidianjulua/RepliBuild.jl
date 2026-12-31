__attribute__((noinline)) static int sx_scale(int x) { return x * 3; }
int sx_use_tail(int x) { return sx_scale(x); }
