# Fixture for test/test_graph_names_live.jl: libraries whose files the
# project's build does not call lib<target>.so, and one with nothing to call.
#
#   world  C shared library, OUTPUT_NAME helloworld: libhelloworld.so, as
#          POCO's Foundation is libPocoFoundation.so.
#   ver    C shared library, OUTPUT_NAME absl_ver, VERSION 1.2, SOVERSION 1:
#          libabsl_ver.so.1.2 with the links libabsl_ver.so.1 and
#          libabsl_ver.so, as Abseil's libabsl_<name>.so.<version>. It holds a
#          counter: one copy in the process means one counter.
#   blank  C++ shared library whose source compiles to no function (Abseil's
#          source_location.cc under C++17): debug info, and nothing to call.
#   user   C shared library linking the three.
#   log_entry  C++ shared library whose target's module name, LogEntry, is a
#          class it only declares (Abseil's absl_log_entry).
#   point  C++ shared library defining the class Point, its target's module
#          name (Abseil's status and absl::Status). In a graph the module gives
#          way (RLogEntry, RPoint) and the types keep their names.
#
# The test makes `ver` with the project's own build too (`[graph]
# project_targets`), so the versioned file and its links exist in the build
# tree; `world` is never built there.
cmake_minimum_required(VERSION 3.20)
project(graph_names_fixture C CXX)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

add_library(world SHARED world/world.c world/world.h)
target_include_directories(world PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/world)
set_target_properties(world PROPERTIES OUTPUT_NAME helloworld)

add_library(ver SHARED ver/ver.c ver/ver.h)
target_include_directories(ver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ver)
set_target_properties(ver PROPERTIES OUTPUT_NAME absl_ver VERSION 1.2 SOVERSION 1)

add_library(blank SHARED blank/blank.cc)

add_library(user SHARED user/user.c user/user.h)
target_include_directories(user PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/user)
target_link_libraries(user PUBLIC world ver blank)

add_library(log_entry SHARED log_entry/log_entry.cc)
add_library(point SHARED point/point.cc)
