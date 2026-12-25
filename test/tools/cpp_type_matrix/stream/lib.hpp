#pragma once
#include <iosfwd>
// Keeps the stream it is given, as a logger's sink does.
class SKeeper {
public:
    explicit SKeeper(std::ostream& os);
    ~SKeeper();
    void say(int v);
private:
    std::ostream& os_;
};
