// The C++ shapes of [wrap.lengths]: members, a virtual one, overloads, a
// reference count, and a pointer into a std::string the wrapper built.
#pragma once
#include <cstddef>
#include <string>

namespace ln {

struct Span { int from; int to; };

class Store {
public:
    explicit Store(int spans);
    virtual ~Store();
    const char *key(size_t *klen) const;
    const Span *spans(int &count) const;
    virtual const char *kind(size_t *n) const;
    const char *data(size_t *n = nullptr) const;        // without the count: up to the zero byte
    const char *part(int from, size_t *n) const;        // beside one that takes no count
    const char *part(int from) const;
    const int *pick(const char *name, size_t *n) const; // two that both take one
    const int *pick(int which, size_t *n) const;
private:
    Span spans_[4];
    int count_;
};

class Named : public Store {
public:
    Named();
    const char *kind(size_t *n) const override;
};

Store *make_named();
void delete_store(Store *s);
const char *tail(const std::string &text, int from, size_t *n);   // into its argument
const int *quiet(int from, size_t *n) noexcept;
const char *same(const char *text, size_t *n) noexcept;
const char *through(const char *text, size_t *n);                 // the same, not noexcept

}  // namespace ln
