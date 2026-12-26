// A library whose functions take, write and return text that is no plain
// `const std::string&`: a `std::string&` it writes, vectors of views, paths, wide and
// UTF strings, and a class of its own that owns its characters.
#pragma once

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <istream>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tp {

// ── A std::string& the function writes ──────────────────────────────────────
void append(std::string& s, const char* t);
std::string swap_out(std::string& s, const std::string& with);       // writes, and returns text
void fail_after(std::string& s);                                     // writes, then throws
void cross(std::string& a, std::string& b);
class Sink {                                                         // keeps the string it writes to
public:
    explicit Sink(std::string& out);
    ~Sink();
    void put(const char* t);
private:
    std::string& out_;
};
int which_ref(std::string& s);                                       // 1 ...beside
int which_ref(const std::string& s);                                 // 2
int which_out(std::string& s);                                       // 1 ...beside
int which_out(int* p);                                               // 2

// ── Views of characters in an array, a view and a list ──────────────────────
int total(const std::vector<std::string_view>& v);
std::string joined(std::vector<std::string_view> v);
std::vector<std::string_view> words(const std::string& s);           // views over its argument
std::vector<std::string_view> fixed_words();
const std::vector<std::string_view>& kept_words();
std::string joined_span(std::span<const std::string_view> v);
std::string joined_list(std::initializer_list<std::string_view> v);
std::size_t wide_total(const std::vector<std::wstring_view>& v);
std::size_t nested_total(const std::vector<std::vector<std::string_view>>& v);
int which_words(const std::vector<std::string_view>& v);             // 1 ...beside
int which_words(const std::vector<std::string>& v);                  // 2

// ── Paths ───────────────────────────────────────────────────────────────────
std::size_t path_length(const std::filesystem::path& p);
std::string path_extension(std::filesystem::path p);
std::filesystem::path path_join(const std::filesystem::path& a, const std::filesystem::path& b);
const std::filesystem::path& path_kept();
void path_up(std::filesystem::path& p);                              // p = p.parent_path()
void path_keep(const std::filesystem::path& p);                      // keeps the address
std::size_t path_kept_length();
int which_path(const std::filesystem::path& p);                      // 1 ...beside
int which_path(const std::string& s);                                // 2
int which_path_c(std::filesystem::path p);                           // 1 ...beside
int which_path_c(const char* s);                                     // 2
int which_path_in(const std::filesystem::path& p);                   // 1 ...beside
int which_path_in(std::istream& s);                                  // 2
int which_path_int(const std::filesystem::path& p);                  // 1 ...beside
int which_path_int(int n);                                           // 2

// ── Wide and UTF strings ────────────────────────────────────────────────────
std::size_t wlen(const std::wstring& s);
std::wstring wtwice(std::wstring s);
std::u8string u8twice(const std::u8string& s);
std::u16string u16twice(const std::u16string& s);
std::u32string u32twice(const std::u32string& s);
std::wstring wlong(int n);
const std::wstring& wkept();
long wsum(const std::wstring& s);                                    // of the characters' values
long u16sum(std::u16string s);
std::size_t wview_len(std::wstring_view v);
long u16view_sum(const std::u16string_view& v);
void wappend(std::wstring& s, const std::wstring& t);
int which_wide(const std::wstring& s);                               // 1 ...beside
int which_wide(const std::string& s);                                // 2
int which_wide_int(const std::wstring& s);                           // 1 ...beside
int which_wide_int(int n);                                           // 2

// ── A class that owns its characters, and is no std::basic_string ───────────
class Label {
public:
    Label(const char* s, std::size_t n);
    Label(const Label& o);
    ~Label();
    const char* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
private:
    char* data_;
    std::size_t size_;
};
std::size_t label_length(const Label& l);
std::size_t label_length_value(Label l);
Label label_twice(const Label& l);
long labels_alive() noexcept;

// ── Members ─────────────────────────────────────────────────────────────────
struct Entry {
    int id;
    std::wstring title;
    std::u16string code;
    std::filesystem::path where;
    std::u32string_view mark;            // a type no function names
};
Entry make_entry(int id);
Entry& shared_entry();
std::size_t entry_title_length(const Entry& e);

}  // namespace tp
