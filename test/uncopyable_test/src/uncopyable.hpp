// Types C++ says it can copy and cannot: a std::vector of what is only moved, and
// every class that holds one.
#pragma once
#include <list>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace un {

// How many Things there are.
int live();

struct Thing {
    int v;
    explicit Thing(int v);
    ~Thing();
    Thing(const Thing&) = delete;
};
typedef std::vector<std::unique_ptr<Thing> > Things;

Things things_make(int n);
int things_sum(const Things& t);
int things_take(Things t);
void things_grow(Things& t, int v);
Things& things_shared();
int thing_value(const Thing* t);

// A class that is only moved, held by value in a list.
struct Token {
    int n;
    std::unique_ptr<Thing> thing;
    explicit Token(int n) : n(n), thing(new Thing(n)) {}
};
std::list<Token> tokens_make(int n);
int token_n(const Token& t);

std::map<int, std::unique_ptr<Thing> > index_make(int n);
std::vector<Things> nested_make(int n, int m);
std::vector<std::pair<int, std::unique_ptr<Thing> > > pairs_make(int n);

// A class whose copy constructor the compiler writes, and cannot compile.
struct Crew {
    int id;
    Things members;
};
Crew crew_make(int id, int n);
int crew_size(const Crew& c);
int crew_take(Crew c);

// A destructor of its own: no move constructor, so a move is the copy.
struct Pinned {
    Things members;
    int id;
    ~Pinned();
};
Pinned pinned_make(int n);
int pinned_size(const Pinned& p);

// Several classes over one uncopyable type: the compiler reports the error once.
#define UN_BOX(N) struct Box##N { Things in; int tag; }; Box##N box##N##_make(int n);
UN_BOX(1) UN_BOX(2) UN_BOX(3) UN_BOX(4) UN_BOX(5) UN_BOX(6)

// Trivially copyable by its assignment and not constructible from another: a vector
// of them is an array none can be built of from outside.
struct Once {
    int v;
    Once() : v(0) {}
    Once(const Once&) = delete;
    Once(Once&&) = default;
    Once& operator=(const Once&) = default;
};
std::vector<Once> onces_make(int n);
int onces_sum(const std::vector<Once>& o);

struct Job {
    int id;
    Things many;
    std::map<int, std::unique_ptr<Thing> > by_id;
    Job();
};
Job* job_global();

}  // namespace un
