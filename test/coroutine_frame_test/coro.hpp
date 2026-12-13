// test_coroutine_frames_live.jl: a minimal lazy coroutine type, the shape of a
// C++20 coroutine API. Each coroutine coro.cpp defines gives the DWARF a frame
// record (`<linkage name>.coro_frame_ty`) the wrapper must not emit.
#pragma once
#include <coroutine>
#include <exception>
#include <utility>

namespace mini {
struct lazy_int {
    struct promise_type {
        int value = 0;
        std::exception_ptr error;
        lazy_int get_return_object() { return lazy_int{std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_value(int v) { value = v; }
        void unhandled_exception() { error = std::current_exception(); }
    };
    std::coroutine_handle<promise_type> h;
    explicit lazy_int(std::coroutine_handle<promise_type> h) : h(h) {}
    lazy_int(lazy_int&& o) noexcept : h(std::exchange(o.h, {})) {}
    ~lazy_int();
    bool done() const;   // out of line: in the library
    int get();           // resumes to completion, returns the value or rethrows
};

lazy_int doubled(int x);    // a coroutine, defined in coro.cpp
lazy_int failing(int x);    // a coroutine that throws
}
