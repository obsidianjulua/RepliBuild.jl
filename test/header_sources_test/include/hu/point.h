/* Fixture for test_header_sources_live.jl: the library's own header. */
#ifndef HU_POINT_H
#define HU_POINT_H

typedef struct hu_point { int x; int y; } hu_point;

#ifdef __cplusplus
extern "C" {
#endif
int hu_norm1(hu_point p);   /* defined by the library's own source */
#ifdef __cplusplus
}
#endif

#endif
