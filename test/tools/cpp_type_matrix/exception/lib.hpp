// An exception class of the library's own, in a header as a library's is: the
// wrapper can give the thrown object only of a class a header declares.
#pragma once
#include <stdexcept>
#include <string>
struct CodedError : std::runtime_error {
    int code;
    CodedError(const std::string& what, int c);
    std::string detail() const;
};
struct FineError : CodedError { int column; FineError(const std::string& what, int c, int col); };
