#include "store.hpp"
#include "lengths.h"
#include <cstring>

namespace ln {

static const int numbers[] = {1, 2, 3, 4, 5};

Store::Store(int spans) : count_(spans) { for (int i = 0; i < 4; i++) spans_[i] = Span{i, 10 * i}; }
Store::~Store() {}
const char *Store::key(size_t *klen) const { *klen = 3; return "k\0yMORE"; }
const Span *Store::spans(int &count) const { count = count_; return count_ < 0 ? nullptr : spans_; }
const char *Store::kind(size_t *n) const { *n = 5; return "store-"; }
const char *Store::data(size_t *n) const { if (n) *n = 4; return "da\0ta"; }
const char *Store::part(int from, size_t *n) const { *n = 2; return "abcdef" + from; }
const char *Store::part(int from) const { return "abcdef" + from; }
const int *Store::pick(const char *name, size_t *n) const { *n = std::strlen(name); return numbers; }
const int *Store::pick(int which, size_t *n) const { *n = 1; return numbers + which; }

Named::Named() : Store(1) {}
const char *Named::kind(size_t *n) const { *n = 3; return "named-"; }

Store *make_named() { return new Named(); }
void delete_store(Store *s) { delete s; }
const char *tail(const std::string &text, int from, size_t *n) { *n = text.size() - from; return text.data() + from; }
const int *quiet(int from, size_t *n) noexcept { *n = 5 - from; return numbers + from; }
const char *same(const char *text, size_t *n) noexcept { *n = std::strlen(text); return text; }
const char *through(const char *text, size_t *n) { *n = std::strlen(text); return text; }

}  // namespace ln
