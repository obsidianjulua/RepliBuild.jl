// Fixture for test_override_virtuality_live.jl: a `final` class that
// overrides every pure virtual of its base, with its members defined at
// global scope through a using-declaration (concurrencpp's
// source/executors/manual_executor.cpp). At -O2 clang writes no
// DW_AT_virtuality on some of those overrides' declarations.
#pragma once
namespace ov {
struct Executor {
    virtual ~Executor();
    virtual bool stopped() const = 0;
    virtual int work() = 0;
    virtual int scaled(int k) const = 0;
};

// Every pure virtual of Executor overridden: a concrete class.
struct Manual final : Executor {
    Manual();
    int work() override;              // calls stopped()
    bool stopped() const override;
    int scaled(int k) const override; // calls stopped()
    void stop();
    bool flag = false;
    int runs = 0;
};

// `scaled(long) const` is another signature: it hides `scaled(int) const`
// and overrides nothing, so Hider is abstract.
struct Hider : Executor {
    Hider();
    int work() override;
    bool stopped() const override;
    int scaled(long k) const;
};

// Calls through the base, as the library's own code would.
int run(Executor *e);
}
