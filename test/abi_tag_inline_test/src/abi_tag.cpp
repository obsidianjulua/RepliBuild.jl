#include "abi_tag.h"

namespace at {

Label* make_label(const std::string& s) { return new Label(s); }
std::string label_raw(const Label& l) { return l.s_; }
int tagged_raw(const Tagged& t) { return t.v_; }

}  // namespace at
