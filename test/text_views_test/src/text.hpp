// A library whose functions take and return text every way but `const char*`:
// views of characters (the standard one and its own), a string with an
// allocator of its own, and references to strings it keeps.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace txt {

// The library's own view of characters, the shape of fmt's: built from a
// pointer and a count, read back by data() and size(), trivially copyable.
class View {
public:
    constexpr View() noexcept : data_(nullptr), size_(0) {}
    constexpr View(const char* s, std::size_t n) noexcept : data_(s), size_(n) {}
    constexpr const char* data() const noexcept { return data_; }
    constexpr std::size_t size() const noexcept { return size_; }
private:
    const char* data_;
    std::size_t size_;
};

// The same two members, and no view: a key and a number.
struct Entry {
    const char* key;
    std::size_t hash;
};

// Declares what a view declares, and owns its characters: it has to be ended,
// so a copy of its bytes is not one. The compiler says so; the name cannot.
class Owner {
public:
    Owner(const char* s, std::size_t n);
    Owner(const Owner& o);
    ~Owner();
    const char* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
private:
    char* data_;
    std::size_t size_;
};

// Declares the same, over bytes that are not `char`.
class Bytes {
public:
    Bytes(const char* s, std::size_t n) noexcept : data_(reinterpret_cast<const unsigned char*>(s)), size_(n) {}
    const unsigned char* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
private:
    const unsigned char* data_;
    std::size_t size_;
};

// How many blocks `Counting` has handed out and not taken back.
long live_blocks() noexcept;
void* counted_allocate(std::size_t bytes);
void counted_deallocate(void* p) noexcept;

// An allocator of the library's own: a string that uses it is a `std::string`
// to no symbol the C++ runtime exports.
template <class T> struct Counting {
    typedef T value_type;
    Counting() noexcept {}
    template <class U> Counting(const Counting<U>&) noexcept {}
    T* allocate(std::size_t n) { return static_cast<T*>(counted_allocate(n * sizeof(T))); }
    void deallocate(T* p, std::size_t) noexcept { counted_deallocate(p); }
    template <class U> bool operator==(const Counting<U>&) const noexcept { return true; }
    template <class U> bool operator!=(const Counting<U>&) const noexcept { return false; }
};
typedef std::basic_string<char, std::char_traits<char>, Counting<char> > OwnString;

// ── Views ───────────────────────────────────────────────────────────────────
std::size_t view_length(std::string_view v);
int view_count(const std::string_view& v, char c);
std::string view_upper(std::string_view v);
long view_sum(std::string_view a, int k, const std::string_view& b);
std::size_t view_length_quiet(std::string_view v) noexcept;
const char* view_data(std::string_view v);
std::size_t own_view_length(View v);
int own_view_first(const View& v);
std::size_t wide_length(std::wstring_view v);
std::size_t entry_hash(Entry e);
std::size_t owner_length(const Owner& o);
std::size_t bytes_length(Bytes b);
// A C string beside a view, under one name.
int kind_of(const char* s);
int kind_of(std::string_view s);
// ...and three under one name, as pugixml's append_child has them.
enum Which { First, Second };
int pick(Which w);
int pick(const char* s);
int pick(std::string_view s);

// ── A string with its own allocator ────────────────────────────────────────
std::size_t own_length(const OwnString& s);
OwnString own_twice(OwnString s);
int own_first(const OwnString& s);

// ── References to strings the library keeps ────────────────────────────────
class Named {
public:
    explicit Named(const char* n);
    const std::string& name() const;
    const std::string& name_quiet() const noexcept;
    std::string& name_writable();
    const std::string* name_address() const;
    void rename(const std::string& n);
    const OwnString& tag() const;
    const std::wstring& wide() const;
private:
    std::string name_;
    OwnString tag_;
    std::wstring wide_;
};
Named& shared_named();
const std::string& greeting();

}  // namespace txt
