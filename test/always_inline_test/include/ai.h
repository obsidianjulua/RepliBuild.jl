// Fixture for test_always_inline_ctors_live.jl: header constructors declared
// `inline __attribute__((always_inline))` (reactphysics3d's
// RP3D_FORCE_INLINE on Vector3, Quaternion, Transform; MSVC's __forceinline;
// Eigen's EIGEN_ALWAYS_INLINE). The forced unit's `-fno-inline` does not stop
// such a constructor from being inlined into its placement-new helper, so no
// C1/C2 comes out of it.
#pragma once
#define AI_FORCE_INLINE inline __attribute__((always_inline))
namespace ai {

// Plain data, always_inline constructors and an always_inline member.
struct V {
    float x, y, z;
    V();
    V(float a, float b, float c);
    float sum() const;
};
AI_FORCE_INLINE V::V() : x(0), y(0), z(0) {}
AI_FORCE_INLINE V::V(float a, float b, float c) : x(a), y(b), z(c) {}
AI_FORCE_INLINE float V::sum() const { return x + y + z; }

// A constructor that computes (rp3d's Quaternion(axis, angle)): no Julia
// field constructor stands in for it.
struct Q {
    float x, y, z, w;
    Q(const V &axis, float angle);
    explicit Q(float s);
};
AI_FORCE_INLINE Q::Q(const V &axis, float angle)
    : x(axis.x * angle), y(axis.y * angle), z(axis.z * angle), w(1.0f - angle) {}
AI_FORCE_INLINE Q::Q(float s) : x(s), y(2 * s), z(3 * s), w(4 * s) {}

// The control: the same shape with plain `inline`.
struct W {
    float x, y;
    W(float a, float b);
};
inline W::W(float a, float b) : x(a), y(b) {}

// Abstract, with an always_inline constructor: C++ builds no `Abs`, and
// neither does the wrapper.
struct Abs {
    int k;
    explicit Abs(int k_);
    virtual ~Abs();
    virtual int get() const = 0;
};
AI_FORCE_INLINE Abs::Abs(int k_) : k(k_) {}

// A member with a copy of its own, so `Counted` is not copied as its bytes.
struct Note {
    int n;
    explicit Note(int v);
    Note(const Note &o);
    ~Note();
};
// A destructor and an always_inline copy constructor that counts its copies:
// a by-value `Counted` is made by that copy, which only the forced unit's
// whole call can run.
extern int counted_copies;
extern int counted_ends;
struct Counted {
    Note note;
    int v;
    explicit Counted(int x);
    Counted(const Counted &o);
    ~Counted();
};
AI_FORCE_INLINE Counted::Counted(const Counted &o) : note(o.note), v(o.v) { ++counted_copies; }
int take_counted(Counted c);
int copies_so_far();
int ends_so_far();

// The library's own functions, which make the same objects in C++.
float use(const V &v, const W &w);
int same_q(const Q &q, float ax, float ay, float az, float angle);
int same_q_scaled(const Q &q, float s);
int abs_get(const Abs *a);
}  // namespace ai
