# Two compilers, one program: main.cpp and gcc_module.cpp are built with the
# GCC fork (this project's compiler), clang_module/ with the clang fork, and
# the three are linked by GCC. See README.md for what this shows and why it
# doesn't link yet.
cmake_minimum_required(VERSION 3.25)

get_filename_component(_repo "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "${_repo}/build/gcc-p2996/artifacts/bin/g++")
endif()
set(XC_CLANG "${_repo}/build/clang-p2996/bin/clang++" CACHE FILEPATH
    "The clang fork, for clang_module/")

project(xc_cross_compiler_mangling CXX)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "Configure this project with the GCC fork; "
                      "XC_CLANG names the clang fork.")
endif()

option(XC_COMPOUND
    "Also call the Node<x * y + x> specialization (GCC can't mangle it yet)" OFF)

include("${_repo}/cmake/reflection_ad_flags.cmake")
add_library(xc_flags INTERFACE)
reflection_ad_set_flags(xc_flags)

include(ExternalProject)
set(_clang_lib
    "${CMAKE_CURRENT_BINARY_DIR}/clang_module/${CMAKE_STATIC_LIBRARY_PREFIX}xc_clang_module${CMAKE_STATIC_LIBRARY_SUFFIX}")
ExternalProject_Add(clang_module_build
    SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/clang_module"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/clang_module"
    CMAKE_ARGS "-DCMAKE_CXX_COMPILER=${XC_CLANG}"
               "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
    INSTALL_COMMAND ""
    BUILD_ALWAYS ON
    BUILD_BYPRODUCTS "${_clang_lib}")

add_library(xc_clang_module STATIC IMPORTED)
set_target_properties(xc_clang_module PROPERTIES IMPORTED_LOCATION "${_clang_lib}")
add_dependencies(xc_clang_module clang_module_build)

add_executable(xc_main main.cpp gcc_module.cpp)
target_link_libraries(xc_main PRIVATE xc_flags xc_clang_module)
if(XC_COMPOUND)
  target_compile_definitions(xc_main PRIVATE XC_COMPOUND)
endif()
