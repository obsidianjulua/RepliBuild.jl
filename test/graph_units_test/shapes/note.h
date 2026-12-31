#ifndef GU_NOTE_H
#define GU_NOTE_H

/* A fragment: it uses a type only shapes.cpp names, so it compiles nowhere
   else. The
   generated units skip what only it declares, with the compiler's message.
   note_length uses the first constructor, which puts the class in the
   library's debug info; the second is used nowhere. */
namespace gu {

class Note {
public:
    Note(const char *s) : s_(s) {}
    Note(const char *s, int n) : s_(s, n) {}
    int length() const;

private:
    GU_NOTE_TEXT s_;
};

}  // namespace gu

#endif
