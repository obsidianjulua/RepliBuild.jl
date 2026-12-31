/* Fixture of test_cstring_void_live.jl: a char* the caller gives back at a void*
   (leveldb_get and leveldb_free). Compiled as C and as C++. */
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
char *cv_text(int n);                    /* malloc()ed: the caller gives it to cv_release() */
void  cv_release(void *p);
int   cv_released(void);
int   cv_first(const void *p);           /* its first byte, -1 for NULL */
int   cv_length(const char *s);
int   cv_sum(const void *p, ...);        /* the first byte and one int */
#ifdef __cplusplus
}
int cv_thunked(const void *p);           /* as cv_first, through a thunk: it may throw */
#endif
