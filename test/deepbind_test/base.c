// A library another wrapped library links: it keeps a count, so a second copy of
// it in the process would start from nothing.
static int count;
int db_next(void) { return ++count; }
