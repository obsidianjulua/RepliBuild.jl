// Fixture for test_member_static_live.jl: a member function beside a static
// member function of the same name. Each function returns something that says
// which of the two ran.
#pragma once
namespace ms {

enum Kind { kChar = 1, kInt = 4, kDouble = 8 };

// A string class of the library's own, with a destructor. Returned by value it
// is an object Julia holds, where a C string is read into a String.
class Text {
public:
    Text(const char* s);
    Text(const Text& o);
    ~Text();
    const char* data() const;
private:
    char* p_;
};

struct Other { int tag; };

class Field {
public:
    explicit Field(Kind k);
    // 1. ROOT's TDataType::GetTypeName: the member returns a class by value,
    //    the static a C string (which brings a `_ptr` function with it).
    Text name();
    static const char* name(Kind k);
    // 2. both return an int
    int size();
    static int size(Kind k);
    // 3. the static takes a pointer to another class
    int rank();
    static int rank(const Other* o);
    // 4. the static takes a pointer to this very class: one signature to Julia
    int twin();
    static int twin(Field* f);
    // 5. the static takes void*: nothing tells that from an object
    int raw();
    static int raw(void* p);
    // 6. a second argument after the receiver
    int scaled(int by);
    static int scaled(Kind k, int by);
private:
    Kind k_;
};

Field* field_new(Kind k);
void field_delete(Field* f);
const char* text_data(const Text& t);

} // namespace ms
