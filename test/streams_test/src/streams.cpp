#include "streams.hpp"
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace st {

int print_point(std::ostream& os, int x, int y) { os << "(" << x << ", " << y << ")"; return x + y; }
void put_bytes(std::ostream& os, int n) { for (int i = 0; i < n; ++i) os.put(static_cast<char>(i & 255)); }
void put_text(std::ostream& os, const std::string& text, int times) { for (int i = 0; i < times; ++i) os << text; }
void write_then_throw(std::ostream& os, int n) {
    os << std::string(static_cast<std::size_t>(n), 'w');
    throw std::runtime_error("after writing " + std::to_string(n));
}
int print_quietly(std::ostream& os, int x) noexcept { os << "quiet " << x; return x; }
void hex_after_seek(std::ostream& os) { os << "abcdef"; os.seekp(1); os << std::hex << 255; }
void print_to(std::ostream* os, int x) { *os << "to " << x; }

std::ostream& operator<<(std::ostream& os, const Point& p) { return os << "<" << p.x << " " << p.y << ">"; }
std::ostream& same(std::ostream& os) { os << "same"; return os; }
std::ostream* same_address(std::ostream& os) { return &os; }
static std::ostringstream& log_() { static std::ostringstream s; return s; }
std::ostream& log() { return log_(); }
std::string log_text() { return log_().str(); }

long count_bytes(std::istream& is) {
    return static_cast<long>(std::distance(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()));
}
long sum_bytes(std::istream& is) noexcept {
    long s = 0;
    for (int c = is.get(); c != std::char_traits<char>::eof(); c = is.get()) s += c;
    return s;
}
long size_by_seeking(std::istream& is) {
    is.seekg(0, std::ios::end);
    long n = static_cast<long>(is.tellg());
    is.seekg(0);
    return n * 1000 + count_bytes(is);
}
std::string first_word(std::istream& is) { std::string w; is >> w; return w; }
std::istream& operator>>(std::istream& is, Point& p) { return is >> p.x >> p.y; }
void read_then_throw(std::istream& is) { throw std::runtime_error("read " + std::to_string(count_bytes(is))); }

int parse(std::string_view text) { return 1000 + static_cast<int>(text.size()); }
int parse(std::istream& is) { return 2000 + static_cast<int>(count_bytes(is)); }
int load(const char* text) { return 1000 + static_cast<int>(std::char_traits<char>::length(text)); }
int load(std::istream& is) { return 2000 + static_cast<int>(count_bytes(is)); }
int blob(const unsigned char* bytes) { return 1000 + bytes[0]; }
int blob(std::istream& is) { return 2000 + static_cast<int>(count_bytes(is)); }
int mixed(std::istream& is, int n) { return 1000 + n + static_cast<int>(count_bytes(is)); }
int mixed(std::istream& is, double x) { return 2000 + static_cast<int>(x) + static_cast<int>(count_bytes(is)); }
int either(std::istream& is) { return 1000 + static_cast<int>(count_bytes(is)); }
int either(std::ostream& os) { os << "either"; return 2000; }
int numbered(int n) { return 1000 + n; }
int numbered(std::istream& is) { return 2000 + static_cast<int>(count_bytes(is)); }

int join(std::ostream& os, std::initializer_list<int> xs) {
    int sum = 0;
    for (int x : xs) { os << (sum == 0 ? "" : ",") << x; sum += x; }
    return sum;
}
int feed(std::initializer_list<unsigned char> bytes) { return 1000 + static_cast<int>(bytes.size()); }
int feed(std::istream& is) { return 2000 + static_cast<int>(count_bytes(is)); }

void copy(std::istream& is, std::ostream& os) { for (int c = is.get(); c != std::char_traits<char>::eof(); c = is.get()) os.put(static_cast<char>(c)); }
void tee(std::ostream& a, std::ostream& b, int x) { a << "a" << x; b << "b" << x; }
std::string describe(std::ostream& os, int n) { os << "described"; return std::string(static_cast<std::size_t>(n), 'd'); }
std::vector<int> digits(std::ostream& os, int n) { std::vector<int> v; for (int i = 0; i < n; ++i) { v.push_back(i); os << i; } return v; }
void fill(std::ostream& os, std::vector<int>& out, int n) { out.assign(static_cast<std::size_t>(n), 7); os << "filled " << n; }

Keeper::Keeper(std::ostream& os, int indent) : os_(os), indent_(indent) {}
Keeper::~Keeper() {}
void Keeper::say(int x) { os_ << std::string(static_cast<std::size_t>(indent_), ' ') << "say " << x << ";"; }
Reader::Reader(std::istream& is) : is_(is) {}
Reader::~Reader() {}
int Reader::next() { int v = -1; is_ >> v; return v; }

int print_wide(std::wostream& os, int x) { os << x; return x; }
int print_file(std::ofstream& os, int x) { os << x; return x; }

}  // namespace st

extern "C" int st_c_print(std::ostream& os, int x) { os << "c " << x; return x; }
