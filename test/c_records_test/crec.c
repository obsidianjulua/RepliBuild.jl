#include "crec.h"
#include <netinet/in.h>
#include <string.h>

int req_fill(void *storage, int kind)
{
    if (kind == 1) {
        struct a_req *a = storage;
        a->kind = 1;
        a->a = 77;
        return (int)sizeof *a;
    }
    struct b_req *b = storage;
    b->kind = kind;
    for (int i = 0; i < 5; i++) b->b[i] = i + 0.5;
    return (int)sizeof *b;
}

double req_sum(const void *storage)
{
    const struct b_req *b = storage;
    double s = 0;
    for (int i = 0; i < 5; i++) s += b->b[i];
    return s;
}

int slots_fill(void *storage)
{
    short tag = -2;
    int list[3] = {10, 20, 30};
    memcpy(storage, &tag, sizeof tag);
    memcpy((char *)storage + 4, list, sizeof list);
    return 16;
}

int addr_fill(void *storage, int port)
{
    struct sockaddr_in in;
    memset(&in, 0, sizeof in);
    in.sin_family = AF_INET;
    in.sin_port = htons((unsigned short)port);
    memcpy(storage, &in, sizeof in);
    return (int)sizeof in;
}
