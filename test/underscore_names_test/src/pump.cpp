#include "pump.hpp"

namespace us {

Pump::Pump() : calls_(0), work_(0) {}
int Pump::flush() { ++calls_; return 1000 + flush_(); }
int Pump::flush(int by) { ++calls_; return 2000 + flush_(by); }
int Pump::flush_() { return ++work_; }
int Pump::flush_(int by) { work_ += by; return work_; }
int Pump::flush_calls() const { return calls_; }
int Pump::drain_() { return 7; }

int thread_id() { return 1; }
int _thread_id() { return 2; }
int __thread_id() { return 3; }
int lone_() { return 42; }
int g_() { return 5; }
int g__() { return 6; }
const char* label() { return "plain"; }
const char* label_(int n) { return n > 0 ? "helper" : "helper0"; }
template <> int get<bool>() { return 11; }
int get_bool() { return 12; }

} // namespace us

int Valve::vent() { return 10 + state; }
int Valve::vent_() { return 20 + state; }
Valve* create_valve(int state) { Valve* v = new Valve; v->state = state; return v; }
void destroy_valve(Valve* v) { delete v; }

extern "C" {
int c_tick(void) { return 100; }
int c_tick_(int by) { return 200 + by; }
}
