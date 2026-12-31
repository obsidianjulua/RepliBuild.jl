// Members another unit of the library only CALLS, through an inline member of
// this header, library removed (Poco::RegularExpression's
// `bool match(subject, offset = 0) const`, called by the inline `operator==`).
#pragma once
#include <string>
namespace cs {
class RE {
public:
    explicit RE(const std::string& pattern);
    ~RE();
    bool match(const std::string& subject, unsigned long offset = 0) const;
    int find(const std::string& subject, unsigned long offset = 0) const;     // called by nothing inline
    // One name with the member above: `match(subject)` on an object, and this on none.
    static bool match(const std::string& subject, const std::string& pattern, int options = 0);
    bool operator==(const std::string& subject) const;
protected:
    int guarded(const std::string& subject, unsigned long offset = 0) const;
private:
    int secret(const std::string& subject, unsigned long offset = 0) const;
    std::string pattern_;
};
inline bool RE::operator==(const std::string& subject) const {
    return match(subject) && guarded(subject) + secret(subject) >= 0;
}
// The other default: a member of a `struct` that states nothing is public.
struct Box {
    explicit Box(int v);
    int shown(int a, int b = 1) const;
    int both() const;
    int v;
private:
    int hidden(int a, int b = 2) const;
};
inline int Box::both() const { return shown(1) + hidden(1); }
// A class with virtual functions, described by the one unit that defines it,
// which calls these members before it does: no declaration states their access
// (concurrencpp::manual_executor::shutdown_requested()).
class Gate {
public:
    explicit Gate(int v);
    virtual ~Gate();
    int first();
    virtual void go(int x);
    int size(int a, int b = 4) const;
private:
    int inner(int a, int b = 5) const;
    int v_;
};
}
