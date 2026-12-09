// Fixture for test_const_twins_live.jl: member functions that come in two
// forms, one for an object that is const and one for an object that is not.
#pragma once
#include <string>
#include <vector>

namespace tw {

struct Cell {
    long value;
};

class Table {
public:
    Table();
    ~Table();

    // The pair that does two different things (jsoncpp's Value::operator[]):
    // the one that is not const adds the row it was asked for, and the const
    // one hands back one shared empty cell.
    Cell& at(int key);
    const Cell& at(int key) const;
    Cell& operator[](int key);
    const Cell& operator[](int key) const;

    // A pair that differs only in the constness of what it hands back.
    Cell* first();
    const Cell* first() const;

    // A pair with a default argument: the short call is an entry point of
    // each form.
    Cell& grow(int key, long start = 7);
    const Cell& grow(int key, long start = 7) const;

    // Pairs where the const form is the one that gives Julia a value.
    long peek(int key) const;                 // a value...
    long& peek(int key);                      // ...beside its address
    const std::string& title() const;         // text...
    std::string& title();                     // ...beside the string's address
    const std::vector<int>& keys() const;     // a vector...
    std::vector<int>& keys();                 // ...beside the vector's address

    // No twin.
    int count() const;
    void clear();

private:
    std::vector<int> keys_;
    std::vector<Cell> cells_;
    std::string title_;
};

// The cell every const lookup of a missing key hands back.
const Cell& shared_empty();
Table* table_new();
void table_delete(Table* t);

}  // namespace tw
