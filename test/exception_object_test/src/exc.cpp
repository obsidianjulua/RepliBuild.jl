#include "exc.hpp"
#include <atomic>

namespace eo {

static std::atomic<long> made{0}, gone{0};
long alive() { return made - gone; }
long destroyed() { return gone; }
static thread_local const void* last = nullptr;
const void* last_made() { return last; }

Error::Error(const std::string& msg, int code) : msg_(msg), code_(code) { ++made; last = this; }
Error::Error(const std::string& msg, const Error& nested, int code)
    : msg_(msg), code_(code), nested_(std::make_shared<Error>(nested)) { ++made; last = this; }
Error::Error(const Error& o) : std::exception(o), msg_(o.msg_), code_(o.code_), nested_(o.nested_) { ++made; }
Error::~Error() noexcept { ++gone; }
const char* Error::what() const noexcept { return "Error"; }
std::string Error::displayText() const { return std::string(what()) + ": " + msg_; }
int Error::code() const noexcept { return code_; }
const Error* Error::nested() const { return nested_.get(); }

SyntaxError::SyntaxError(const std::string& msg, int column) : Error(msg, 22), column_(column) {}
const char* SyntaxError::what() const noexcept { return "Syntax error"; }
std::string SyntaxError::displayText() const { return Error::displayText() + " at " + std::to_string(column_); }
int SyntaxError::column() const { return column_; }

Exception::Exception(const std::string& msg) : Error(msg, 1) {}

Located::Located(int line) : line_(line) {}
Located::~Located() {}
int Located::line() const { return line_; }
FileError::FileError(const std::string& msg, int line) : Located(line), Error(msg, 2) {}

Unrelated::Unrelated() : std::runtime_error("unrelated") {}
int Unrelated::nothing() const { return 0; }

int refusal_why(const Refusal& r) { return r.why; }
int reason_why(const Reason* r) { return r->why; }

Shared::Shared() {}
int Shared::id() const { return 7; }

// Declared in no header.
class Hidden : public std::logic_error {
public:
    Hidden() : std::logic_error("hidden") {}
    int secret() const { return 9; }
};

int fail(int kind) {
    switch (kind) {
    case SYNTAX: throw SyntaxError("a message long enough that no string keeps it inside itself", 7);
    case NESTED: throw Error("outer", SyntaxError("inner", 3), 5);
    case FILE_ERROR: throw FileError("no such file", 41);
    case STD: throw std::runtime_error("plain runtime error");
    case INT: throw 42;
    case REFUSAL: { Refusal r; r.why = 13; r.amount = 2.5; throw r; }
    case HIDDEN: throw Hidden();
    case EXCEPTION: throw Exception("named like a Julia type");
    default: return kind;
    }
}

int apply(const std::function<int(int)>& f, int x) { return f(x) + 1; }

}  // namespace eo
