// A class handed out behind std::shared_ptr and std::unique_ptr, as a library
// that keeps its objects on the heap hands them out (spdlog's loggers,
// concurrencpp's executors). Read by test_smart_pointee_live.jl.
#pragma once
#include <memory>

namespace sp {

// What a Box begins with: a base at offset 0, whose `this` is the Box's own.
struct Base {
    int tag;
    explicit Base(int t);
    int base_tag() const;
};

// A second base, not at offset 0: a Box's `Second*` is not the Box's address.
struct Second {
    int second;
    explicit Second(int s);
    int second_value() const;
};

struct Box : Base, Second {
    int v;
    explicit Box(int v);
    ~Box();
    int get() const;
    int add(int d);                        // changes the object: seen through every holder
    int get_quick() const noexcept;        // a plain call, not a thunk
};

// An unrelated class with a layout.
struct Other {
    int w;
    explicit Other(int w);
    ~Other();
    int get() const;
};

std::shared_ptr<Box> make_shared_box(int v);
std::unique_ptr<Box> make_unique_box(int v);
std::shared_ptr<Box> make_empty_box();     // holds no object
Box make_box_value(int v);                 // a Box by value: held as a Box

int read_box(const Box* b);                // a free function taking a Box*
int read_box_ref(const Box& b);            // ...and a Box&
int read_base(const Base* b);              // ...and a pointer to the base it begins with
int read_other(const Other* o);
long use_count(const std::shared_ptr<Box>& p);   // the smart pointer itself, by reference
int live_boxes();                          // Boxes not yet destroyed

}  // namespace sp
