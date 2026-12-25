// Structs that hold what a library's structs hold, in a header as they are.
#pragma once
#include <array>
#include <atomic>
#include <complex>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>
enum class Level { Low = 1, High = 5 };
struct Part { int id; double weight; };
struct Inner { std::string text; int n; };
struct Record {
    int plain = 0;
    Level level = Level::Low;
    double raw[3] = {0, 0, 0};
    std::string name;
    std::string_view view;
    std::vector<int> numbers;
    std::vector<std::string> tags;
    std::vector<Part> parts;
    std::map<std::string, int> attrs;
    std::set<int> ids;
    std::deque<int> queue;
    std::optional<std::string> note;
    std::variant<int, std::string> choice;
    std::array<int, 3> dims{};
    std::complex<double> z;
    std::pair<int, double> pr;
    std::pair<std::string, int> spr;
    std::tuple<int, std::string> tup;
    std::vector<bool> bits;
    std::wstring wide;
    std::function<int(int)> fn;
    std::shared_ptr<Part> shared;
    Inner inner;
};
// What cannot be copied, or not written: only by the library's own pointer.
struct Job {
    std::atomic<int> count{3};
    std::unique_ptr<Part> owned;
    std::unique_ptr<Part> none;
    std::vector<std::unique_ptr<Part>> many;
    std::mutex mx;
    const int fixed = 11;
    Part& chosen;
    explicit Job(Part& p);
};
