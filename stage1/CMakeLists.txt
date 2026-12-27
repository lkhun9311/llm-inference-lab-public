cmake_minimum_required(VERSION 3.20)
project(stage1 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)        # -O3; the numbers on the page are from this build
endif()

add_executable(e7_stride e7_stride.cpp)
add_executable(e8_half_accum e8_half_accum.cpp)
add_executable(e7b_stride_sweep e7b_stride_sweep.cpp)

# A Python extension module: C++ called from Python (pybind11 from the lab venv).
find_package(Python 3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(labext labext.cpp)
