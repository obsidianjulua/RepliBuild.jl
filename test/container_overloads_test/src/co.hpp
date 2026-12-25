// Fixture for test_container_overloads_live.jl: overloads of one name that take
// containers of different elements, the shape of tinygltf::Value's constructors.
// Every function returns a number that says which of them ran and how many
// elements it was given; `last()` is what the elements were.
#pragma once
#include <map>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>
namespace co {

class Cell {
public:
    typedef std::vector<Cell> Array;
    typedef std::map<std::string, Cell> Object;
    Cell();                                     // which() 0
    explicit Cell(int i);                       // 100, number() i
    explicit Cell(const Array& a);              // 200 + size
    explicit Cell(const Object& o);             // 300 + size
    explicit Cell(std::vector<unsigned char>&& b);          // 400 + size
    explicit Cell(const std::vector<int>& v);               // 500 + size
    explicit Cell(const std::vector<std::string>& v);       // 600 + size
    Cell(const Cell& o);
    Cell& operator=(const Cell& o);
    ~Cell();
    int which() const;
    int number() const;
    bool operator<(const Cell& o) const;
private:
    int which_ = 0;
    int number_ = 0;
    std::string text_;                         // keeps it from being plain data
};
int live();                                    // how many Cell there are
std::string last();

// Two sequences, one of plain data and one of objects, and nothing else.
int two(const Cell::Array& a);                  // 200 + size
int two(std::vector<unsigned char>&& b);       // 400 + size

// Every kind at once. The `&&` one is the `const&` one's twin.
int all(int i);                                // 100
int all(const Cell::Array& a);                  // 200 + size
int all(const Cell::Object& o);                 // 300 + size
int all(const std::vector<unsigned char>& b);  // 700 + size
int all(std::vector<unsigned char>&& b);       // 400 + size
int all(const std::vector<int>& v);            // 500 + size
int all(const std::vector<std::string>& v);    // 600 + size

// Two sequences of plain data.
int plain(const std::vector<int>& v);          // 500 + size
int plain(const std::vector<std::string>& v);  // 600 + size

// Beside a `const char*`, which takes bytes (tinygltf's set).
int text(const char* s);                       // 800 + strlen
int text(const Cell::Array& a);                 // 200 + size
int text(const Cell::Object& o);                // 300 + size
int text(std::vector<unsigned char>&& b);      // 400 + size

// A map beside a sequence of plain data.
int mapped(const Cell::Object& o);              // 300 + size
int mapped(const std::vector<int>& v);         // 500 + size

// By value, and written.
int taken(Cell::Array a);                       // 200 + size
int taken(std::vector<int> v);                 // 500 + size
int grown(Cell::Array& a);                      // 200 + size before; appends Cell(99)
int grown(std::vector<int>& v);                // 500 + size before; appends 99

// One form each: the elements an object goes into.
int one_vector(const Cell::Array& a);
int one_set(const std::set<Cell>& s);
int one_map(const Cell::Object& o);
int one_optional(const std::optional<Cell>& v);
int one_variant(const std::variant<int, Cell>& v);
struct Holder {
    Holder();
    ~Holder();
    std::vector<Cell> cells;
    std::map<std::string, Cell> named;
    std::set<Cell> sorted;
    std::optional<Cell> maybe;
};
std::string held_in(const Holder& h);

Cell::Array make_cells(int n);                   // Cell(0) … Cell(n - 1)
Cell::Object make_named();                      // "a" => Cell(1), "b" => Cell(2)
std::vector<int> make_ints(int n);
std::vector<unsigned char> make_bytes(int n);
std::vector<std::string> make_strings(int n);
Cell::Array* new_cells(int n);                   // a typed pointer; free_cells ends it
void free_cells(Cell::Array* a);
}
