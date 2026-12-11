#ifndef GU_NOTE_H
#define GU_NOTE_H

/* A fragment: it uses std::string and includes nothing, so it compiles only
   after a header that declares it (shapes.cpp includes <string> first). The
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
    std::string s_;
};

}  // namespace gu

#endif
