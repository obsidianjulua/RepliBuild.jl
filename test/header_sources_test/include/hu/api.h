/* Fixture for test_header_sources_live.jl: an implementation file in header
   form. It DEFINES functions with external linkage, so exactly one unit may
   include it, and the library's own source does not. It uses hu_point and
   hu_norm1 without including hu/point.h: that header must come first. */
#ifndef HU_API_H
#define HU_API_H

#ifdef __cplusplus
extern "C" {
#endif
int hu_sum(hu_point p) { return p.x + p.y; }
int hu_scaled(hu_point p, int k) { return hu_norm1(p) * k; }
#ifdef __cplusplus
}

/* A class declared in the header source, with a constructor nothing uses: the
   build's other units, which would define it, may not include this header. */
struct HuBox {
    int w;
    explicit HuBox(int v) : w(v) {}
    int area() const { return w * w; }
};
extern "C" int hu_box_area(const HuBox* b) { return b->area(); }
#endif

#endif
