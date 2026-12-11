#ifndef GREET_H
#define GREET_H
/* The greeting read at load from <library dir>/../share/greet/greeting.txt,
   or "" when that file was not there. */
const char *greet_text(void);
/* The directory the library found itself in at load. */
const char *greet_dir(void);
/* Opens <library dir>/libplug.so by path and calls its plug_bump: the
   counter's new value, or -1 when the library cannot be opened. */
int greet_plug(void);
#endif
