#pragma once
/* Library-free fixture for types that share a bare name in different scopes
   (test_scoped_names_live.jl). DWARF names each by its bare name; ROOT has
   `TDirectory::TContext` beside `TVirtualPad::TContext`, and an `EStatusBits`
   in many of its classes. Each type here is its own Julia type under its
   scoped name (`sn_Directory_Context`), crosses by value, and keeps its
   enumerators; the bare names stay bound to the types RepliBuild 4.6 gave
   them, which are Pad's `Context`, `Status` and `Mode`, and reals' `Cell`
   and `Row`. Every function returns what says which type it was given. */
namespace sn {

// ROOT's shape: a namespace enum whose members a class enum of another name
// repeats with the same values (`ROOT::EObjBits`, `TObject::EStatusBits`).
// Pad's EStatusBits is emitted only once names are scoped (the old rule kept
// Directory's for the name), so it must not take `kCanDelete` from EObjBits.
enum EObjBits { kCanDelete = 1, kMustCleanup = 8 };
// Pad's Mode, which the old rule kept for the name `Mode`, shares `kShared`
// with Tone: the old wrapper bound it as `Mode_kShared`, which must still work.
enum Tone { kShared = 1 };

class Directory {
public:
    // one of two classes named Context
    class Context {
    public:
        explicit Context(Directory* d);
        int depth() const;
        Directory* dir;
        bool active;
        bool wait;
        Context* prev;
        Context* next;
    };
    enum Status { kOpen = 1, kClosed = 2 };
    enum Mode { kNone = 0, kRead = 1 };          // shares kNone with Pad::Mode
    enum EStatusBits { kAnchor = 64 };
    enum { kMaxDepth = 64, kOnHeap = 0x01000000 };   // unnamed: constants, no type
    enum { kLimit = 10 };                        // Pad's kLimit is 20
    // A virtual class of a name Pad has too: one type info to the reader of
    // virtual classes, two types here; each call must take its own slot.
    class Walker {
    public:
        virtual ~Walker();
        virtual int first() const;
        virtual int second() const;
        int base = 1;
    };
    explicit Directory(int id);
    Status status() const;
    int id;
};

class Pad {
public:
    // the other
    class Context {
    public:
        explicit Context(bool interactive);
        bool interactive() const;
        bool fInteractive;
        Pad* saved;
    };
    enum Status { kDrawn = 16, kHidden = 32, kFrozen = 64 };
    enum Mode { kEdit = 4, kNone = 9, kShared = 5 };
    enum EStatusBits { kCanDelete = 1, kMustCleanup = 8, kPadOnly = 32 };
    enum { kMaxDepth = 64 };                     // Directory's, with its value
    enum { kLimit = 20 };
    enum : unsigned { kBig = 0x80000000u };      // does not fit a Cint
    class Walker {
    public:
        virtual ~Walker();
        virtual int only() const;
        double scale = 2.5;
    };
    Pad();
    Status status() const;
    int n;
};

// Two bases, the second a split type: its upcast helper was `Combo_as_Context`.
class Combo : public Pad, public Pad::Context {
public:
    explicit Combo(int k);
    int k;
};
Combo* combo_new(int k);

Directory::Context dir_context(Directory* d);      // each returned by value
Pad::Context pad_context(bool interactive);
int depth_of(const Directory::Context& c);          // and taken by reference
bool is_interactive(const Pad::Context& c);
long sizes();                                       // sizeof both, as C++ sees them
Directory* directory_new(int id);
void directory_delete(Directory* d);
int status_code(Directory::Status s);
int pad_status_code(Pad::Status s);
int dir_mode_code(Directory::Mode m);
int pad_mode_code(Pad::Mode m);
Pad::Mode pad_mode(int edit);

// Same name, same size and member names in two scopes: only a member's type
// tells the Cells apart (int and float go in different registers), and only
// the Cell they hold tells the Rows apart.
namespace ints  { struct Cell { int v; };   struct Row { Cell c; int n; }; }
namespace reals { struct Cell { float v; }; struct Row { Cell c; int n; }; }
int int_row(ints::Row r);
float real_row(reals::Row r);
reals::Row make_real_row(float v, int n);
int dir_limit();                                    // Directory::kLimit + kMaxDepth
unsigned pad_big();
int objbits_code(EObjBits b);
int tone_code(Tone t);
int dir_bits_code(Directory::EStatusBits b);
int pad_bits_code(Pad::EStatusBits b);
Directory::Walker* dir_walker();                    // first() 11, second() 12
Directory::Walker* deep_walker();                   // overrides second(): 22
Pad::Walker* pad_walker();                          // only() 7

} // namespace sn
