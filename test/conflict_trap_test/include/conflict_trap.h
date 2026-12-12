#ifndef CONFLICT_TRAP_H
#define CONFLICT_TRAP_H

/* Library-free fixture for a bare type name several types share, as
   llama.cpp's pimpl `impl`s do. DWARF names a type by its bare name.

   Across scopes (`alpha::impl`, `beta::impl` here) the scope tells them apart
   (`Compiler._scope_shared_names!`): each is a type of its own, and every
   function below that takes or returns one is called.

   In ONE scope nothing tells them apart. alpha.cpp and beta.cpp each define
   their own `ct_state`, `ct_level` and `ct_tone` in an anonymous namespace
   (in the .cpp files, not here), which DWARF names alike, as C allows a
   `struct state` in each of two files: the build keeps one definition per
   name, so a function passing `ct_state` by value, or a record holding one,
   is a trap. An enum crosses as an integer of
   its width, so `ct_tone` (4 bytes in both) is still called; `ct_level`
   (1 byte and 4 bytes) is not. */

namespace alpha {
struct impl { int n_layer; int n_head; };                   /* 8 B */
enum Mode { MODE_X = 0, MODE_Y = 1 };                       /* 4 B */
enum class Kind : unsigned char { K_A = 0, K_B = 1 };       /* 1 B */
}

namespace beta {
struct impl { double scores; int n_vocab; };                /* 16 B */
enum Mode { MODE_P = 0, MODE_Q = 1, MODE_R = 2 };           /* 4 B */
enum class Kind : int { K_P = 0, K_Q = 7 };                 /* 4 B */
}

struct Duo { int a; int b; };                               /* one type */
struct Holder { alpha::impl i; int k; };                    /* holds alpha::impl */

extern "C" {
/* C linkage, so exception routing does not apply: these are plain calls. */
int ct_impl_sum(alpha::impl v);
int ct_holder_sum(Holder h);
int ct_alpha_kind(alpha::Kind k);
int ct_duo_sum(Duo d);
int ct_mode_value(alpha::Mode m);
int ct_impl_ptr_sum(const alpha::impl *v);
}

/* C++ linkage and may throw: thunks. */
double ct_vocab_score(beta::impl v);
beta::Kind ct_kind(int x);
int ct_duo_twice(Duo d);
int ct_beta_mode(beta::Mode m);

#endif
