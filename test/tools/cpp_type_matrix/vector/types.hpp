#pragma once
struct P2 { int x; int y; };
enum class Hue { Red = 1, Green = 4 };
// A class with a destructor: an element is an object, not plain data.
struct VTok { int v; explicit VTok(int x); VTok(const VTok& o); ~VTok(); int value() const; };
