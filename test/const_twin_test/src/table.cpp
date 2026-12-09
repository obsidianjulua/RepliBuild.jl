#include "table.hpp"

namespace tw {

static Cell g_empty = {0};
const Cell& shared_empty() { return g_empty; }

Table::Table() : title_("untitled") { cells_.reserve(64); keys_.reserve(64); }
Table::~Table() {}

Cell& Table::at(int key) {
    for (std::size_t i = 0; i < keys_.size(); ++i) if (keys_[i] == key) return cells_[i];
    keys_.push_back(key);
    cells_.push_back(Cell{0});
    return cells_.back();
}
const Cell& Table::at(int key) const {
    for (std::size_t i = 0; i < keys_.size(); ++i) if (keys_[i] == key) return cells_[i];
    return g_empty;
}
Cell& Table::operator[](int key) { return at(key); }
const Cell& Table::operator[](int key) const { return at(key); }

Cell* Table::first() { return cells_.empty() ? nullptr : &cells_[0]; }
const Cell* Table::first() const { return cells_.empty() ? nullptr : &cells_[0]; }

Cell& Table::grow(int key, long start) { Cell& c = at(key); c.value = start; return c; }
const Cell& Table::grow(int key, long) const { return at(key); }

long Table::peek(int key) const { return at(key).value; }
long& Table::peek(int key) { return at(key).value; }
const std::string& Table::title() const { return title_; }
std::string& Table::title() { return title_; }
const std::vector<int>& Table::keys() const { return keys_; }
std::vector<int>& Table::keys() { return keys_; }

int Table::count() const { return (int)keys_.size(); }
void Table::clear() { keys_.clear(); cells_.clear(); }

Table* table_new() { return new Table(); }
void table_delete(Table* t) { delete t; }

}  // namespace tw
