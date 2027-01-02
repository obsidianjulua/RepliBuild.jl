// C++ objects whose destructors wait, and functions that do (test_blocking_live.jl).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <thread>

namespace bl {

using Job = int (*)(int);

// Calls the function on a thread of its own; the destructor waits for it.
class Pool {
public:
    explicit Pool(std::function<int(int)> f);
    ~Pool();
private:
    std::thread worker_;
};

// Returned by value, and held by a smart pointer.
class Held {
public:
    explicit Held(Job f);
    Held(Held&&) = default;
    ~Held();
private:
    std::thread worker_;
};
Held make_held(Job f);
std::shared_ptr<Held> share_held(Job f);

// Deleted through its vtable.
class Runner {
public:
    virtual ~Runner();
    virtual int id() const;
};
Runner* start_runner(Job f);

int wait_for(Job f);                 // may throw
int wait_quietly(Job f) noexcept;    // may not
std::string wait_name(Job f, const std::string& prefix);
int answers();

}

// Made and deleted by the library's own functions: the wrapper has a class that calls them.
class Gate {
public:
    explicit Gate(bl::Job f);
    ~Gate();
    int id() const;
private:
    std::thread worker_;
};
Gate* create_gate(bl::Job f);
void delete_gate(Gate* g);
