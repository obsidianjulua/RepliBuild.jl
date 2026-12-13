// Fixture for test_const_twins_live.jl: member functions that come in two
// forms, one for an object that is const and one for an object that is not.
#pragma once
#include <string>
#include <vector>

namespace tw {

struct Cell {
    long value;
};

// What `slot` hands back, by value: a record of one pointer.
struct Slot {
    Cell* cell;
};

// Two records `begin` hands back: one for a table that is not const, one for
// a const table (an iterator beside a const iterator).
struct Iter {
    Cell* cell;
    int form;      // 1: from the form that is not const
};
struct ConstIter {
    const Cell* cell;
    int form;      // 2: from the const form
};

class Table;
// A proxy for one row's flag (a bit array's `reference`): what the form that
// is not const hands back.
struct Bit {
    Table* owner;
    int key;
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

    // A pair of member function TEMPLATES, instantiated by [types]
    // instantiate. A template's symbol carries its return type, which differs
    // in const (yaml-cpp's Node::operator[]<Key>): the one that is not const
    // adds the row, the const one does not.
    template <class K> const Slot slot(const K& k) const {
        for (std::size_t i = 0; i < keys_.size(); ++i)
            if (keys_[i] == int(k)) return Slot{const_cast<Cell*>(&cells_[i])};
        return Slot{nullptr};
    }
    template <class K> Slot slot(const K& k) { return Slot{&at(int(k))}; }
    template <class K> const long& value(const K& k) const { return at(int(k)).value; }
    template <class K> long& value(const K& k) { return at(int(k)).value; }

    // A pair whose parameter is spelled two ways: the string by value and by
    // const& (nlohmann/json's operator[](key_type) beside
    // operator[](const key_type&) const). One Julia method; the one that is
    // not const adds the name.
    Cell& named(std::string name);
    const Cell& named(const std::string& name) const;
    int named_count() const;

    // A pair returning two different records (an iterator beside a const
    // iterator). C++ calls the first on a table that is not const.
    Iter begin();
    ConstIter begin() const;

    // A proxy pair: the const form gives the flag as a bool, the other a
    // proxy record for it. Julia keeps the bool.
    bool flag(int key) const;
    Bit flag(int key);

    // No twin.
    int count() const;
    void clear();

private:
    std::vector<int> keys_;
    std::vector<Cell> cells_;
    std::string title_;
    std::vector<std::string> names_;
    std::vector<Cell> named_;
};

// The cell every const lookup of a missing key hands back.
const Cell& shared_empty();
Table* table_new();
void table_delete(Table* t);

}  // namespace tw
