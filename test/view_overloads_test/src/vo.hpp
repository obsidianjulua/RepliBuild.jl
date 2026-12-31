// Overloads of one name that take a view of characters at one position. Each
// function answers its own number times 10000, plus 100 times the length of its
// first text and the length of its second (or its number), so a call says which
// function ran and what it was given.
#pragma once
#include <cstddef>
#include <string>
#include <string_view>

namespace vo {

// toml::parse's shape: the same view first, told apart by the second argument.
int parse(std::string_view doc, std::string_view path);     // 1
int parse(std::string_view doc, std::string&& path);        // 2

// The same view by value, and by const&, beside two numbers.
int at(std::string_view s, int n);                          // 3
int at(std::string_view s, double x);                       // 4
int ref(const std::string_view& s, int n);                  // 5
int ref(const std::string_view& s, double x);               // 6

// A view beside a const char* or a std::string that no call can reach too.
int pick(std::string_view s, int n);                        // 7
int pick(const char* s, double x);                          // 8
int tell(std::string_view s, double x);                     // 9
int tell(const std::string& s, int n);                      // 10

// A view beside a const char*, and nothing else tells them apart: a Julia
// string goes to the const char*, as it always did.
enum class Kind { empty, named };
int add(const char* s);                                     // 11
int add(std::string_view s);                                // 12
int add(Kind k);                                            // 13
int both(std::string_view a, std::string_view b);           // 14
int both(const char* a, const char* b);                     // 15
// Two of a view, one of them beside a const char* with the same second argument.
int over(std::string_view s, int n);                        // 16
int over(std::string_view s, double x);                     // 17
int over(const char* s, int n);                             // 18

// A member function taking a view beside a static taking a const char*: to
// Julia, functions of two and of one argument.
class Store {
public:
    int find(std::string_view key) const;                   // 19
    static int find(const char* key, int a, int b);         // 20
    int get(std::string_view key) const;                    // 21
    static int get(const char* key);                        // 22
    int pad = 0;
};
Store* make_store();
void free_store(Store* s);

}
