// spdlog's details::circular_q<T> over details::async_msg: a class template
// whose copy constructor is defaulted over a std::vector<T>, instantiated on
// an element C++ will only move. Nothing in the library copies a ring<item>,
// so it compiles; the copy is an error only once something asks for it, and
// clang's notes for it stop at the defaulted definition, naming no line of
// whoever asked. With HQ_COPYABLE the element copies: the control.
#pragma once
#include <cstddef>
#include <utility>
#include <vector>
namespace hq {
struct item {
  item() = default;
#ifdef HQ_COPYABLE
  item(const item&) = default;
#else
  item(const item&) = delete;            // move-only, as async_msg
#endif
  item(item&&) = default;
  item& operator=(item&&) = default;
  int v = 0;
};
template <class T> struct ring {
  ring() = default;
  explicit ring(std::size_t n) : v_(n) {}
  ring(const ring&) = default;
  ring(ring&& o) noexcept : v_(std::move(o.v_)) {}
  std::size_t size() const { return v_.size(); }
  std::vector<T> v_;
};
// No move constructor, so what passes a tray by value copies it.
struct tray {
  explicit tray(std::size_t n) : r(n) {}
  tray(const tray&) = default;
  ring<item> r;
};
struct counter {
  int n = 0;
  int value() const { return n; }        // inline, emitted by no unit: a forced row
  int weigh(tray t, int scale = 2) const { return static_cast<int>(t.r.size()) * scale; }
};
// Counted by its users: `delete` from outside does not compile, and the error
// is in the unit's `del<T>` helper.
class shared {
 public:
  explicit shared(int v) : v_(v) {}
  int get() const { return v_; }
  void unref() { if (--refs_ == 0) delete this; }
 protected:
  ~shared() { v_ = 0; }
 private:
  int v_;
  int refs_ = 1;
};
enum class mode { plain, doubled };
struct box {
  box();
  ring<item> r;
  counter c;
  int size() const;
};
}  // namespace hq
