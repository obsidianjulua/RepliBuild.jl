/* Fixture for test/test_signal_guard_live.jl: a library that, like CERN ROOT's
   libCore, installs its own handlers for signals Julia's runtime handles in
   its static initializers. Its handler says so and ends the process. */
#include <signal.h>
#include <string.h>
#include <unistd.h>

static void sigtaker_handler(int sig) {
    static const char msg[] = "SIGTAKER: the library's handler ran\n";
    (void)sig;
    write(2, msg, sizeof msg - 1);
    _exit(3);
}

__attribute__((constructor)) static void sigtaker_take(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = sigtaker_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, 0);
    sigaction(SIGBUS, &sa, 0);
    sigaction(SIGUSR2, &sa, 0);
}

int sigtaker_answer(void) { return 42; }
