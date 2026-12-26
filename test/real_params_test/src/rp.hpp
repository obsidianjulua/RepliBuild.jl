// Fixture for test_real_params_live.jl: `double` and `float` parameters given
// Julia's other real numbers, alone and beside every kind of overload. An
// overloaded function returns a number that says which of them ran.
#pragma once
#include <complex>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>
namespace rp {

// 1. Alone: `noexcept` ones are called with a plain call, the others through a thunk.
double half(double x) noexcept;
double halff(float x) noexcept;                     // the float it was given, as a double
double mixed(double a, float b, int c);
double sum8(float a, double b, float c, double d, float e, double f, float g, double h);

// 2. Beside other overloads.
int beside_int(int x);                              int beside_int(double x);
int beside_intf(int x) noexcept;                    int beside_intf(float x) noexcept;
int beside_float(float x);                          int beside_float(double x);
int beside_bool(bool x);                            int beside_bool(double x);
int beside_text(const char* s);                     int beside_text(double x);
int beside_string(const std::string& s);            int beside_string(double x);
enum class Mode { Off, On, Seven = 7 };
int beside_enum(Mode m);                            int beside_enum(double x);
int beside_optional(std::optional<double> x);       int beside_optional(double x);
int beside_variant(const std::variant<int, double>& x);    int beside_variant(double x);
int beside_vector(const std::vector<double>& x);    int beside_vector(double x);
int beside_complex(const std::complex<double>& x);  int beside_complex(double x);
std::complex<double> make_complex(double re, double im);
int beside_function(std::function<double(double)> f);      int beside_function(double x);
int two(int a, const char* s);                      int two(double a, const std::string& s);

// 3. A class made with `new`, a member beside a static, a default argument.
class Dial {
public:
    explicit Dial(double at, float step = 0.5f);
    virtual ~Dial();
    double at() const;
    double turn(double by);
    double turn(int clicks);                        // `step` each
    int which() const;
    static int which(double x);
private:
    double at_;
    float step_;
    std::string name_;
};

// 4. A variadic function.
double add_all(double first, int n, ...);
}

// 5. A class a factory makes: its constructor and the methods named without the class.
class Slab {
public:
    Slab(double w, double h) : w_(w), h_(h) {}
    virtual ~Slab() {}
    double area() const;
    double grow(double by);
    double grow(int times);
    double tilt(float angle);
private:
    double w_, h_;
};
Slab* make_slab(double w, float h);
