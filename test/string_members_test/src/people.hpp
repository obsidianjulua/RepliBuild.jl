// A library whose records hold std::string members, for
// test_string_members_live.jl: returned by value, handed out by pointer,
// nested in another record, changed by the library afterwards.
#pragma once
#include <memory>
#include <string>
#include <utility>

namespace ppl {

struct Person {                 // a string between plain members
    int id;
    std::string name;
    double score;
};

struct Tagged {                 // two strings, and a record that holds one
    std::string label;
    Person owner;
    std::string note;
};

// A string with an allocator of its own, as an engine with its own memory has.
template <class T> struct Arena : std::allocator<T> {
    Arena() = default;
    template <class U> Arena(const Arena<U>&) {}
    template <class U> struct rebind { typedef Arena<U> other; };
};
typedef std::basic_string<char, std::char_traits<char>, Arena<char>> OwnString;

struct Settings {
    OwnString title;            // read like any string: only its characters are read
    std::wstring wide;          // not decoded: its bytes
    const std::string* linked;  // a pointer to a string: an address
    std::string tags[2];        // an array of strings: its bytes
    int level;
};

Person make_person(int id, const char* name, double score);
Tagged make_tagged(const char* label, int id, const char* name, const char* note);
Settings make_settings(const char* title, int level);
std::pair<std::string, int> make_pair_of(const char* s, int n);

const Person* first_person();   // one the library owns
Person* shared_person();        // one the library owns and changes
void rename(Person& p, const char* name);
int name_length(const Person& p);
Tagged* shared_tagged();

}  // namespace ppl
