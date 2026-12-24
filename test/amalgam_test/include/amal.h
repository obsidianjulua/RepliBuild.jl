#pragma once
namespace amal {
class Counter {
public:
    Counter() : n_(0) {}
    explicit Counter(int start) : n_(start) {}
    int bump() { return ++n_; }
    int get() const { return n_; }
    int late(int by) const;
private:
    int n_;
};
struct Shared {
    int a;
    int b;
    int first() const { return a; }
};
int library_version();
}
