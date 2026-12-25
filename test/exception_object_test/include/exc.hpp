// An exception hierarchy whose information is in the object, not in what():
// the shape of Poco::Exception. See test_exception_objects_live.jl.
#pragma once
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

namespace eo {

// How many Error objects are alive, and how many were destroyed.
long alive();
long destroyed();
// Where the last Error was made: a thrown one is made where it stays.
const void* last_made();

class Error : public std::exception {
public:
    Error(const std::string& msg, int code);
    Error(const std::string& msg, const Error& nested, int code);
    Error(const Error& o);
    ~Error() noexcept override;
    const char* what() const noexcept override;          // a fixed name
    virtual std::string displayText() const;             // the useful text
    int code() const noexcept;                           // a plain call
    const Error* nested() const;                         // null for none
private:
    std::string msg_;
    int code_;
    std::shared_ptr<Error> nested_;
};

class SyntaxError : public Error {
public:
    SyntaxError(const std::string& msg, int column);
    const char* what() const noexcept override;
    std::string displayText() const override;
    int column() const;
private:
    int column_;
};

// Named like a Julia type, as Poco::Exception is.
class Exception : public Error {
public:
    explicit Exception(const std::string& msg);
};

// Its Error is not at the start of the object.
class Located {
public:
    explicit Located(int line);
    virtual ~Located();
    virtual int line() const;
private:
    int line_;
};
class FileError : public Located, public Error {
public:
    FileError(const std::string& msg, int line);
};

// Never thrown here.
class Unrelated : public std::runtime_error {
public:
    Unrelated();
    int nothing() const;
};

// Not a std::exception.
struct Reason { int why; };
struct Refusal : Reason { double amount; };
int refusal_why(const Refusal& r);
int reason_why(const Reason* r);

// Not thrown, and derived from something of std that is no exception.
class Shared : public std::enable_shared_from_this<Shared> {
public:
    Shared();
    int id() const;
};

// Throws by kind; returns kind when it is none of these.
enum Kind { SYNTAX = 1, NESTED = 2, FILE_ERROR = 3, STD = 4, INT = 5, REFUSAL = 6, HIDDEN = 7, EXCEPTION = 8 };
int fail(int kind);
int apply(const std::function<int(int)>& f, int x);

}  // namespace eo
