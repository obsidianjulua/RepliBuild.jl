#include "foreign.h"

namespace fr {

static long word(const void* p) { return *static_cast<const long*>(p); }

Padded::Padded(int n) : text_(static_cast<std::size_t>(n), 'p') {}
Padded::Padded(const Padded&) = default;
Padded::~Padded() {}
Padded::operator View() const { return View{text_.data(), text_.size()}; }
long Padded::mark() const { return mark_; }

Token::Token(int n) : text_(static_cast<std::size_t>(n), 't') {}
Token::Token(const Token&) = default;
Token::~Token() {}
long Token::mark() const { return mark_; }
Token make_token(int n) { return Token(n); }

Widget::Widget(int n) : mark_(MARK + 2), seen_(SEEN + 2 + 0 * n) {}
Widget::~Widget() {}
long Widget::mark() const { return mark_; }
Widget* create_widget(int n) { return new Widget(n); }
void destroy_widget(Widget* w) { delete w; }

Base::Base(int n) { base_mark += n; }
Base::~Base() {}
long Base::base_value() const { return base_mark; }
Second::Second() {}
Second::~Second() {}
long Second::second_value() const { return second_mark; }
Leaf::Leaf(int n) : Base(n) {}
Leaf::~Leaf() {}
Multi::Multi(int n) : Base(n) {}
Multi::~Multi() {}

Failure::Failure(int n) : why_(static_cast<std::size_t>(n), 'f') {}
Failure::~Failure() {}
const char* Failure::what() const noexcept { return why_.c_str(); }

Box::Box(int n) : box_mark(1000 + n) {}
Box::~Box() {}
std::shared_ptr<Box> make_box(int n) { return std::make_shared<Box>(n); }

class Declared { public: long mark = 555; };
Declared* the_declared() { static Declared d; return &d; }

long string_ref(std::string& s) { return static_cast<long>(s.size()); }
long string_cref(const std::string& s) { return static_cast<long>(s.size()); }
long string_ptr(std::string* s) { return static_cast<long>(s->size()); }
long string_ref_plain(std::string& s) noexcept { return static_cast<long>(s.size()); }
long string_ptr_plain(std::string* s) noexcept { return static_cast<long>(s->size()); }
long ints_ref(std::vector<int>& v) { return word(&v); }
long ostream_ref(std::ostream& o) { return word(&o); }
long boxes_ref(std::shared_ptr<Box>& p) { return word(&p); }
long declared_ref(Declared& d) { return word(&d); }
long exception_ref(const std::exception& e) { return static_cast<long>(std::string(e.what()).size()); }
long exception_ptr(const std::exception* e) { return static_cast<long>(std::string(e->what()).size()); }
long box_ptr(const Box* b) { return b->box_mark; }
long box_plain(const Box* b) noexcept { return b->box_mark; }
long base_ptr(const Base* b) { return b->base_mark; }
long second_ptr(const Second* s) { return s->second_mark; }
long number_ptr(const int* p) { return *p; }
long anything(void* p) { return p ? word(p) : -1; }

std::string& kept_string() { static std::string s = "kept"; return s; }
std::vector<int>& kept_ints() { static std::vector<int> v = {1, 2, 3}; return v; }

Reader::Reader() {}
long Reader::pick(std::string& s) { reads += static_cast<long>(s.size() * 0 + 1); return 1; }
long Reader::pick(const std::string&) { ++reads; return 2; }
long Reader::pick(View) { ++reads; return 3; }
long pick(std::string&) { return 1; }
long pick(const std::string&) { return 2; }
void grow(std::string& s, int n) { s.append(static_cast<std::size_t>(n), '!'); }
long grow(const std::string& s, int n) { return static_cast<long>(s.size()) + n; }

} // namespace fr
