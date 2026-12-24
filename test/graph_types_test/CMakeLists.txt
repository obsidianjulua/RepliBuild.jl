# Fixture for test/test_graph_types_live.jl: libraries of a graph whose
# templates, header-only functions and header-only classes a recipe asks for
# in [graph.types.<target>].
#
#   box     C++ shared library compiled with hidden visibility: a class
#           template, function templates, inline functions and a class in its
#           headers that none of its sources uses
#   crate   C++ shared library linking box: takes and returns box's Box<int>
#   part    static library folded into crate
#   cside   C shared library
#   heads   interface target: headers only, builds nothing
#   lone    C++ shared library nothing here links
#   hollow  C++ shared library whose source compiles to nothing: what its
#           table asks for is all it has
cmake_minimum_required(VERSION 3.20)
project(gt_fixture C CXX)

add_library(heads INTERFACE)
target_include_directories(heads INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/box)

add_library(box SHARED box/box.cpp box/box.h)
target_link_libraries(box PUBLIC heads)
target_compile_features(box PUBLIC cxx_std_17)
# As a project that marks its API does: whatever RepliBuild instantiates is
# hidden by the compile, and reaches the wrapper only if the link exports it.
set_target_properties(box PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_library(part STATIC part/part.cpp part/part.h)
target_include_directories(part PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/part)

add_library(crate SHARED crate/crate.cpp crate/crate.h)
target_include_directories(crate PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/crate)
target_link_libraries(crate PUBLIC box PRIVATE part)

add_library(cside SHARED cside/cside.c)
target_link_libraries(crate PRIVATE cside)

add_library(lone SHARED part/part.cpp)

add_library(hollow SHARED hollow/hollow.cpp)
target_link_libraries(hollow PUBLIC heads)
