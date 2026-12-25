#include <stdexcept>
#include <string>
#include <system_error>
#include "lib.hpp"
int ex_runtime(int x) { if (x < 0) throw std::runtime_error("negative input"); return x; }
int ex_out_of_range(int x) { if (x > 9) throw std::out_of_range("too large"); return x; }
int ex_custom(int x);
struct MyError : std::exception { const char* what() const noexcept override { return "my error"; } };
int ex_custom(int x) { if (x == 0) throw MyError(); return x; }
int ex_int(int x) { if (x == 0) throw 42; return x; }
std::error_code ec_make(int v) { return std::error_code(v, std::generic_category()); }
int ec_value(std::error_code e) { return e.value(); }
CodedError::CodedError(const std::string& what, int c) : std::runtime_error(what), code(c) {}
std::string CodedError::detail() const { return std::string(what()) + " #" + std::to_string(code); }
FineError::FineError(const std::string& what, int c, int col) : CodedError(what, c), column(col) {}
int ex_coded(int x) { if (x == 0) throw CodedError("bad code", 17); return x; }
int ex_fine(int x) { if (x == 0) throw FineError("bad column", 18, 4); return x; }
