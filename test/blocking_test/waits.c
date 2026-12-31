/* C functions that wait for another thread (test_blocking_live.jl). */
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>

typedef int (*bl_job)(int);
typedef struct { double at[3]; } bl_point;

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static int held, done, answer;
static atomic_int waiting;

static void *work(void *f) {
  int r = ((bl_job)f)(41);
  pthread_mutex_lock(&m);
  answer = r; done = 1;
  pthread_cond_broadcast(&changed);
  pthread_mutex_unlock(&m);
  return 0;
}

/* Calls `f` on a thread of its own and waits until that thread says it is done. */
int bl_run(bl_job f) {
  pthread_t t;
  done = 0;
  if (pthread_create(&t, 0, work, (void *)f)) return -1;
  pthread_mutex_lock(&m);
  while (!done) pthread_cond_wait(&changed, &m);
  pthread_mutex_unlock(&m);
  pthread_join(t, 0);
  return answer;
}

/* A lock any thread may release; no function pointer anywhere. */
int bl_lock(void) {
  pthread_mutex_lock(&m);
  atomic_fetch_add(&waiting, 1);
  while (held) pthread_cond_wait(&changed, &m);
  atomic_fetch_sub(&waiting, 1);
  held = 1;
  pthread_mutex_unlock(&m);
  return 1;
}
void bl_unlock(void) {
  pthread_mutex_lock(&m);
  held = 0;
  pthread_cond_broadcast(&changed);
  pthread_mutex_unlock(&m);
}
int bl_waiting(void) { return atomic_load(&waiting); }

/* Every shape of call the key changes, for its value. */
const char *bl_rest(const char *s, int from) { return s + from; }
bl_point bl_scale(bl_point p, double by) {
  for (int i = 0; i < 3; i++) p.at[i] *= by;
  return p;
}
double bl_dot(const double *x, const double *y, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) s += x[i] * y[i];
  return s;
}
int bl_sum(const char *kinds, ...) {
  va_list ap;
  int s = 0;
  va_start(ap, kinds);
  for (; *kinds; kinds++) s += *kinds == 'i' ? va_arg(ap, int) : (int)va_arg(ap, double);
  va_end(ap);
  return s;
}
int bl_refused(long double x) { return (int)x; }
