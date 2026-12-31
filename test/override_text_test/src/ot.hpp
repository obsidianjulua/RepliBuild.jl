// Text between C++ and the Julia functions it calls, beside a std::string by
// value (test_override_text_live.jl).
#pragma once
#include <cstdarg>
#include <functional>
#include <string>

namespace ot {

// A `const char*` given back to C++, which reads it now or keeps it.
class Named {
public:
    virtual ~Named();
    virtual const char* name() const = 0;
    virtual const char* label(int id) { return id < 0 ? nullptr : "own"; }
    virtual char* buffer() { return nullptr; }                       // C++ writes to it
    virtual const unsigned char* bytes() const { return nullptr; }
};
int fill_buffer(Named& n);                         // writes "x" to buffer(); -1 for none
int first_byte(const Named& n);                    // of bytes(); -1 for none
std::string greet(const Named& n);                 // "hello " and the name; "(null)" for none
bool same_address(const Named& n);                 // two calls of name() give one address
void keep_name(const Named& n);                    // the pointer, not the text
std::string kept_name();
std::string both_labels(Named& n, int a, int b);   // two results held at once
int race_labels(Named& n, int threads, int rounds);   // labels that did not read back as their number
std::string call_text(const std::function<const char*(int)>& f, int v);
void keep_text_function(std::function<const char*(int)> f);
std::string kept_function_labels(int a, int b);    // two results of the kept one, held at once
void drop_text_function();

// A std::string a Julia function is to fill.
class Filter {
public:
    virtual ~Filter();
    virtual void create(int n, std::string* dst) const = 0;   // appends to *dst
    virtual void shorten(std::string& s) const { s += "/own"; }
};
std::string build(const Filter& f, int n, const std::string& start);
std::string build_none(const Filter& f);                      // create() given a null pointer
std::string shortened(const Filter& f, const std::string& start);
void append_twice(std::string* dst, int n);                   // the library's own way to write one
std::string filled(const std::function<void(std::string&)>& f, const std::string& start);

// A va_list, which only a function that knows the format can read.
class Logger {
public:
    virtual ~Logger();
    virtual void logv(const char* format, std::va_list ap) = 0;
    virtual int first(std::va_list ap) { return va_arg(ap, int); }
};
void log_line(Logger& l, int n, double x, const std::string& s);   // "n=%d x=%.2f s=%s"
int first_of(Logger& l, int n);
// Inline members nothing calls, one with a default argument.
struct Reader {
    int base;
    int next(std::va_list ap) const { return base + va_arg(ap, int); }
    int plus(std::va_list ap, int extra = 5) { return va_arg(ap, int) + extra; }
};
int reader_base(const Reader& r);

}  // namespace ot
