# The clang half of the example: a static library built with the clang fork.
# The parent project (built with the GCC fork) builds this through
# ExternalProject, since one CMake project has one C++ compiler.
cmake_minimum_required(VERSION 3.25)
project(xc_clang_module CXX)

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/reflection_ad_flags.cmake")
add_library(xc_flags INTERFACE)
reflection_ad_set_flags(xc_flags)

add_library(xc_clang_module STATIC clang_module.cpp)
target_include_directories(xc_clang_module PRIVATE "${CMAKE_CURRENT_LIST_DIR}/..")
target_link_libraries(xc_clang_module PRIVATE xc_flags)
