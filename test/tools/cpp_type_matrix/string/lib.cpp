#include <string>
std::string str_make(int n) { return std::string(n, 'a'); }
int str_len_ref(const std::string& s) { return (int)s.size(); }
int str_len_val(std::string s) { return (int)s.size(); }
void str_append(std::string& s, const char* t) { s += t; }
static std::string g_str = "global text";
const std::string& str_global() { return g_str; }
std::string* str_global_ptr() { return &g_str; }
// A std::string that is a member of a record.
struct StrRec { int id; std::string name; };
StrRec strrec_make(int id, const char* name) { return StrRec{id, name}; }
static StrRec g_rec{5, "a member of a record the library owns"};
const StrRec* strrec_global() { return &g_rec; }
std::string& str_global_ref() { return g_str; }
static const std::string* g_kept = nullptr;
void str_keep(const std::string& s) { g_kept = &s; }
int str_kept_len() { return (int)g_kept->size(); }
