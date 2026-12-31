/* Records Julia holds as bytes, and records an array of an enum used to make
 * bytes (test_blob_accessors_live.jl). One source, compiled as C and as C++. */
#ifdef __cplusplus
extern "C" {
#endif

typedef enum color { RED = 1, GREEN, BLUE } color;
struct pt { int x, y; };
union word { int i; float f; void *p; };

/* An array of an enum, and records holding that record. */
struct pal { int n; enum color c[3]; };
struct book { int id; struct pal pages[2]; };
struct op { int type; enum color regs[2]; const struct pt *at; const char *name; };
struct detail { unsigned short groups[3]; unsigned char writeback; union { struct op sh; struct pal arm; int type; }; };

/* Bytes in Julia: packed. */
#pragma pack(push, 1)
struct line {
    char tag;
    struct pt p[2];
    enum color k[2];
    enum color one;
    int raw[3];
    int type;
    const struct pt *best;
    struct pt **table;
    const char *name;
    void *any;
    const enum color *hue;
    union word *words;          /* a union: its pointer stays untyped */
    struct pal pals[2];
};
struct sheet { char c; struct line l[2]; struct line last; };   /* bytes holding bytes */
#pragma pack(pop)

/* Bytes in Julia: one member is a named union. */
struct node { union word key; struct pt links[2]; int count; const struct pt *best; union word w[2]; };

void pal_fill(struct pal *p);
struct pal pal_make(void);
int pal_sum(struct pal p);
void book_fill(struct book *b);
void op_fill(struct op *o);
int op_check(const struct op *o);
void detail_fill(struct detail *d);
int detail_check(const struct detail *d);
void line_fill(struct line *l);
int line_check(const struct line *l);
void sheet_fill(struct sheet *s);
int sheet_check(const struct sheet *s);
void node_fill(struct node *n);
int node_check(const struct node *n);

#ifdef __cplusplus
}
#endif
