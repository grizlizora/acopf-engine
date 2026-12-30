cmake_minimum_required(VERSION 3.20)
project(acopf_gpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(APPLE AND NOT CMAKE_OSX_ARCHITECTURES)
  set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64")
endif()

add_library(acopf_gpu SHARED src/acopf_gpu_backend.cpp)
target_include_directories(acopf_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(NOT MSVC)
  target_compile_options(acopf_gpu PRIVATE -O3 -Wall -Wextra)
endif()
