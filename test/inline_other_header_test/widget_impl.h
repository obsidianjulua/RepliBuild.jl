// Widget's members, inline, outside the class. Declares no type of its own,
// so it is in no record's decl_files.
#pragma once
#include "widget.h"

namespace ih {

namespace detail {
int& made_count();
int& ended_count();
}  // namespace detail

inline Widget::Widget() : p_(std::make_shared<int>(0)) { ++detail::made_count(); }
inline Widget::Widget(int v) : tag_("widget"), p_(std::make_shared<int>(v)) { ++detail::made_count(); }
inline Widget::Widget(const Widget& rhs) : tag_(rhs.tag_), p_(rhs.p_) { ++detail::made_count(); }
inline Widget::~Widget() { ++detail::ended_count(); }
inline int Widget::get() const { return *p_; }
inline void Widget::set(int v) { *p_ = v; }
inline bool Widget::shared_with(const Widget& rhs) const { return p_ == rhs.p_; }

}  // namespace ih
