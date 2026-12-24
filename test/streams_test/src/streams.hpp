// The fixture of test_streams_live.jl: functions that take the standard
// streams of `char`, and types that only look like one.
#pragma once
#include <fstream>
#include <initializer_list>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace st {

struct Point { int x; int y; };

// Printers.
int print_point(std::ostream& os, int x, int y);
void put_bytes(std::ostream& os, int n);            // 0, 1, …, 255, 0, …
void put_text(std::ostream& os, const std::string& text, int times);
void write_then_throw(std::ostream& os, int n);
int print_quietly(std::ostream& os, int x) noexcept;
void hex_after_seek(std::ostream& os);              // writes, seeks back, overwrites
void print_to(std::ostream* os, int x);             // a pointer: no Julia IO

std::ostream& operator<<(std::ostream& os, const Point& p);
std::ostream& same(std::ostream& os);
std::ostream* same_address(std::ostream& os);
std::ostream& log();                                // the library's own stream
std::string log_text();

// Readers.
long count_bytes(std::istream& is);
long sum_bytes(std::istream& is) noexcept;
long size_by_seeking(std::istream& is);
std::string first_word(std::istream& is);
std::istream& operator>>(std::istream& is, Point& p);
void read_then_throw(std::istream& is);

// Overloads: which one ran is the thousands digit.
int parse(std::string_view text);
int parse(std::istream& is);
int load(const char* text);
int load(std::istream& is);
int blob(const unsigned char* bytes);
int blob(std::istream& is);
int mixed(std::istream& is, int n);
int mixed(std::istream& is, double x);
int either(std::istream& is);
int either(std::ostream& os);
int numbered(int n);
int numbered(std::istream& is);

// A list of initial values with a stream in one call, and beside one.
int join(std::ostream& os, std::initializer_list<int> xs);
int feed(std::initializer_list<unsigned char> bytes);
int feed(std::istream& is);

// Two streams, and a return built in the caller's buffer.
void copy(std::istream& is, std::ostream& os);
void tee(std::ostream& a, std::ostream& b, int x);
std::string describe(std::ostream& os, int n);
std::vector<int> digits(std::ostream& os, int n);
void fill(std::ostream& os, std::vector<int>& out, int n);

// Classes that keep the stream they are given.
class Keeper {
public:
    explicit Keeper(std::ostream& os, int indent = 0);
    ~Keeper();
    void say(int x);
private:
    std::ostream& os_;
    int indent_;
};
class Reader {
public:
    explicit Reader(std::istream& is);
    ~Reader();
    int next();
private:
    std::istream& is_;
};

// No Julia IO goes here.
int print_wide(std::wostream& os, int x);
int print_file(std::ofstream& os, int x);
}  // namespace st

extern "C" int st_c_print(std::ostream& os, int x);
