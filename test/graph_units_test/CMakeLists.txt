# Fixture for test/test_graph_units_live.jl: the units a single library's
# build compiles after its first link (inline constructors and member
# functions, calls with default arguments left out, the objects a function
# returns by value that have to be ended, the standard library's strings and
# vectors, thread-local globals), built for the libraries of a graph.
#
#   shapes  C++ shared library: classes whose headers define constructors and
#           members nothing in the library uses, out-of-line members with
#           default arguments, a class with a destructor returned by value,
#           std::string and std::vector crossings, a thread-local global,
#           and a header that compiles only after another (note.h)
#   scene   C++ shared library linking shapes: its own inline members and
#           defaults, and shapes' classes described by its debug info too,
#           whose inline members are shapes' to define
#   table   C++ shared library of constants and no function, which scene
#           links: its surface is its globals
cmake_minimum_required(VERSION 3.20)
project(gu_fixture CXX)

add_library(shapes SHARED shapes/shapes.cpp shapes/shapes.h shapes/note.h)
target_include_directories(shapes PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/shapes)
target_compile_features(shapes PUBLIC cxx_std_17)
# As a CMake project asks for them (ROOT does): colour and warnings, which a
# generated unit must not take for errors.
target_compile_options(shapes PRIVATE -fdiagnostics-color=always -Wall -Wextra -Wshadow)

add_library(table SHARED table/table.cpp table/table.h)
target_include_directories(table PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/table)
target_compile_features(table PUBLIC cxx_std_17)

add_library(scene SHARED scene/scene.cpp scene/scene.h)
target_include_directories(scene PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/scene)
target_link_libraries(scene PUBLIC shapes table)
