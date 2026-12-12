# Fixture for test/test_graph_project_targets_live.jl: a library, and a target
# of the project's own build that puts a file the library would read at run
# time into the build tree. Nothing depends on that target, so only
# `[graph] project_targets` makes it.
cmake_minimum_required(VERSION 3.20)
project(pt_fixture C)

add_library(pt SHARED pt.c)

add_custom_target(pt_data
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/share/pt
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/data.txt
          ${CMAKE_BINARY_DIR}/share/pt/data.txt
  VERBATIM)
