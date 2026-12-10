#include "field.hpp"
#include <cstdlib>
#include <cstring>
#include <string>

namespace ms {

Text::Text(const char* s) : p_(strdup(s)) {}
Text::Text(const Text& o) : p_(strdup(o.p_)) {}
Text::~Text() { free(p_); }
const char* Text::data() const { return p_; }

static const char* kind_name(Kind k) {
    return k == kChar ? "char" : k == kInt ? "int" : k == kDouble ? "double" : "?";
}

Field::Field(Kind k) : k_(k) {}

Text Field::name() { return Text((std::string("member:") + kind_name(k_)).c_str()); }
const char* Field::name(Kind k) {
    return k == kChar ? "static:char" : k == kInt ? "static:int" : k == kDouble ? "static:double" : "static:?";
}

int Field::size() { return 100 + static_cast<int>(k_); }
int Field::size(Kind k) { return static_cast<int>(k); }

int Field::rank() { return 1000 + static_cast<int>(k_); }
int Field::rank(const Other* o) { return o->tag; }

int Field::twin() { return 1; }
int Field::twin(Field*) { return 2; }

int Field::raw() { return 1; }
int Field::raw(void*) { return 2; }

int Field::scaled(int by) { return 1000 + static_cast<int>(k_) * by; }
int Field::scaled(Kind k, int by) { return static_cast<int>(k) * by; }

Field* field_new(Kind k) { return new Field(k); }
void field_delete(Field* f) { delete f; }
const char* text_data(const Text& t) { return t.data(); }

} // namespace ms
