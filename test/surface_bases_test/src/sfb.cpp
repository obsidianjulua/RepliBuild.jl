#include "sfb.hpp"
namespace sfb {
Item make_item(double w, long n) { Item i; i.w = w; i.n = n; return i; }
double item_total(Item i) { return i.w + 100.0 * i.n; }
double item_total_ref(const Item &i) { return i.w + 100.0 * i.n; }
Leaf make_leaf(int r, int a, int b, int l) { Leaf x; x.root = r; x.mid[0] = a; x.mid[1] = b; x.leaf = l; return x; }
int leaf_total(Leaf l) { return l.root + 10 * l.mid[0] + 100 * l.mid[1] + 1000 * l.leaf; }
double tagged_total(long, long, long, long, long, long, long, Tagged t) {
    return t.v[0] + 10.0 * t.v[1] + 100.0 * t.v[2] + 1000.0 * t.v[3] + 10000.0 * t.id;
}
VDerived *shared_vderived() { static VDerived d; d.vb = 3; d.vd = 4; return &d; }
std::vector<Pt<long>> points(int n) {
    std::vector<Pt<long>> v;
    for (long i = 0; i < n; i++) v.push_back({i, 2 * i});
    return v;
}
long points_total(const std::vector<Pt<long>> &v) { long s = 0; for (auto &p : v) s += p.x + 10 * p.y; return s; }
Box *shared_box() { static Box b{std::make_shared<Held>(Held{9})}; return &b; }
static Unused unused{1};
int touch() { return unused.nothing_names_it; }
}
