// test_vptr_blob_live.jl: a polymorphic class the wrapper emits as a byte
// blob (packed, so Julia fields cannot lay it out), whose vtable pointer DWARF
// names `_vptr$Base`; and a polymorphic class with a bitfield, which the
// wrapper emits as a bitfield record with a getter per member.
#pragma once
namespace vb {
struct Base {
    virtual ~Base();
    virtual int kind() const;
};
struct __attribute__((packed)) Poly : Base {
    Poly();
    int kind() const override;
    char flag;
    int n;
};
Poly* make_poly();
int poly_n(const Poly* p);
int poly_flag(const Poly* p);
int poly_kind(const Poly* p);      // through the vtable: 2
void free_poly(Poly* p);

struct Bits {
    virtual ~Bits();
    unsigned k : 3;
};
Bits* make_bits();
void free_bits(Bits* b);
}
