# Fixture for test/test_graph_run_tree_live.jl: libraries that find files
# beside themselves at run time, as a library that knows its own install
# layout does (CERN ROOT finds its tree from where libCore is).
#
#   greet  C shared library. When it loads it reads
#          <its directory>/../share/greet/greeting.txt, found through dladdr
#          and realpath; greet_plug() opens <its directory>/libplug.so by path
#          and bumps plug's counter through that handle.
#   plug   C shared library with a counter: one copy in the process means
#          one counter, whoever bumps it.
#
# The build tree is laid out like the install tree: libraries in lib/, the
# greeting in share/greet/, so the project runs from either.
cmake_minimum_required(VERSION 3.20)
project(runtree_fixture C)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
configure_file(data/greeting.txt ${CMAKE_BINARY_DIR}/share/greet/greeting.txt COPYONLY)

add_library(plug SHARED plug/plug.c plug/plug.h)
target_include_directories(plug PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/plug)

add_library(greet SHARED greet/greet.c greet/greet.h)
target_include_directories(greet PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/greet)
target_link_libraries(greet PRIVATE ${CMAKE_DL_LIBS})

install(TARGETS greet plug LIBRARY DESTINATION lib)
install(FILES data/greeting.txt DESTINATION share/greet)
