// What each position of a C++ function reads when it is given an object of
// another class (test_foreign_objects_live.jl). Every reader here only looks at
// the words of the object it is handed, so a wrong call answers a number the
// probe recognises instead of ending the process.
#pragma once
#include <cstddef>
#include <exception>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

namespace fr {

// The first two words of a `Padded`, a `Token` and a `Widget`: a `std::string`'s
// `size()` reads the second.
constexpr long MARK = 0x5041;
constexpr long SEEN = 4242;

struct View {
    const char* data;
    std::size_t size;
};

// Made with `new` (`ManagedPadded`); C++ converts one to a `View`.
class Padded {
    long mark_ = MARK;
    long seen_ = SEEN;
    std::string text_;
public:
    explicit Padded(int n);
    Padded(const Padded&);
    ~Padded();
    operator View() const;
    long mark() const;
};

// Returned by value and held (`Owned`).
class Token {
    long mark_ = MARK + 1;
    long seen_ = SEEN + 1;
    std::string text_;
public:
    explicit Token(int n);
    Token(const Token&);
    ~Token();
    long mark() const;
};
Token make_token(int n);

// Made by a factory function (`Widget`, with a finalizer).
class Widget {
    long mark_;
    long seen_;
public:
    explicit Widget(int n);
    ~Widget();
    long mark() const;
    friend Widget* create_widget(int n);
};
Widget* create_widget(int n);
void destroy_widget(Widget* w);

// A class others derive from: `Leaf` begins with it, and `Multi` has a second
// base that is not at its start.
class Base {
public:
    long base_mark = 77;
    explicit Base(int n);
    virtual ~Base();
    long base_value() const;
};
class Second {
public:
    long second_mark = 88;
    Second();
    virtual ~Second();
    long second_value() const;
};
class Leaf : public Base {
public:
    explicit Leaf(int n);
    ~Leaf() override;
};
class Multi : public Base, public Second {
public:
    explicit Multi(int n);
    ~Multi() override;
};

// Derives from a class the wrapper has no struct for.
class Failure : public std::exception {
    std::string why_;
public:
    explicit Failure(int n);
    ~Failure() override;
    const char* what() const noexcept override;
};

class Box {
public:
    long box_mark;
    explicit Box(int n);
    ~Box();
};
std::shared_ptr<Box> make_box(int n);

class Declared;                       // defined in the source alone
Declared* the_declared();

// The readers.
long string_ref(std::string& s);
long string_cref(const std::string& s);
long string_ptr(std::string* s);
long string_ref_plain(std::string& s) noexcept;
long ints_ref(std::vector<int>& v);
long ostream_ref(std::ostream& o);
long boxes_ref(std::shared_ptr<Box>& p);
long declared_ref(Declared& d);
long exception_ref(const std::exception& e);
long exception_ptr(const std::exception* e);
long box_ptr(const Box* b);
long box_plain(const Box* b) noexcept;
long base_ptr(const Base* b);
long second_ptr(const Second* s);
long number_ptr(const int* p);
long anything(void* p);

std::string& kept_string();           // a string of the library's
std::vector<int>& kept_ints();

// The shape of simdjson's `parser::iterate`.
class Reader {
public:
    long reads = 0;
    Reader();
    long pick(std::string& s);          // 1
    long pick(const std::string& s);    // 2
    long pick(View v);                  // 3
};
long pick(std::string& s);              // 1
long pick(const std::string& s);        // 2
void grow(std::string& s, int n);       // writes
long grow(const std::string& s, int n);

} // namespace fr
