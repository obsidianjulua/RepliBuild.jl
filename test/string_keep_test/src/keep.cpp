#include "keep.h"

#include <utility>

namespace sk {

int Keep::tag() const { return 3; }
int Peek::tag() const { return 4; }

static const char* remembered_p = nullptr;
static size_t remembered_n = 0;

void remember(const std::string& s) noexcept { remembered_p = s.data(); remembered_n = s.size(); }
const char* remembered() noexcept { return remembered_p; }
size_t remembered_length() noexcept { return remembered_n; }

void append_to(std::string& s, const char* t) { s += t; }
void append_nx(std::string& s, const char* t) noexcept { s += t; }

size_t count_a(std::string s) {
    size_t n = 0;
    for (char c : s) n += (c == 'a');
    return n;
}

size_t length_of(const std::string& s) { return s.size(); }

size_t consume(std::string s) {
    std::string mine = std::move(s);
    return mine.size();
}

}  // namespace sk
