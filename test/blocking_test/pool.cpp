#include "pool.hpp"
#include <atomic>
#include <chrono>
#include <string>

namespace bl {

static std::atomic<int> sum{0};
template <class F> static std::thread later(F f) {
    return std::thread([f] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        sum += f(41);
    });
}

Pool::Pool(std::function<int(int)> f) : worker_(later(f)) {}
Pool::~Pool() { worker_.join(); }

Held::Held(Job f) : worker_(later(f)) {}
Held::~Held() { if (worker_.joinable()) worker_.join(); }
Held make_held(Job f) { return Held(f); }
std::shared_ptr<Held> share_held(Job f) { return std::make_shared<Held>(f); }

Runner::~Runner() {}
int Runner::id() const { return 1; }
struct Threaded : Runner {
    std::thread worker;
    explicit Threaded(Job f) : worker(later(f)) {}
    ~Threaded() override { worker.join(); }
    int id() const override { return 2; }
};
Runner* start_runner(Job f) { return new Threaded(f); }

int wait_for(Job f) { int r = 0; std::thread([&] { r = f(41); }).join(); return r; }
int wait_quietly(Job f) noexcept { int r = 0; std::thread([&] { r = f(41); }).join(); return r; }
std::string wait_name(Job f, const std::string& prefix) { return prefix + std::to_string(wait_for(f)); }
int answers() { return sum; }

}

Gate::Gate(bl::Job f) : worker_(bl::later(f)) {}
Gate::~Gate() { worker_.join(); }
int Gate::id() const { return 7; }
Gate* create_gate(bl::Job f) { return new Gate(f); }
void delete_gate(Gate* g) { delete g; }
