/* Types of a C library named with [wrap.rename_types]. */
typedef struct rc_loop_s { int ticks; double at; } rc_loop_t;
enum rc_kind { RC_ONE = 1, RC_TWO = 2 };
union rc_any { int i; double d; };
typedef struct rc_handle rc_handle;            /* only declared */
struct rc_node { struct rc_node *next; rc_handle *owner; int value; };
struct rc_holder { struct rc_loop_s loop; enum rc_kind kind; };

rc_loop_t rc_loop_make(int ticks);
int rc_loop_ticks(const rc_loop_t *l);
enum rc_kind rc_kind_other(enum rc_kind k);
union rc_any rc_any_of(double d);
double rc_any_d(const union rc_any *a);
rc_handle *rc_open(int id);
int rc_id(rc_handle *h);
int rc_node_sum(const struct rc_node *n);
int rc_holder_sum(struct rc_holder h);
