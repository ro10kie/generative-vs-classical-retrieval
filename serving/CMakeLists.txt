# C++ online retrieval path (docs/design.md, section 6.4).
#   cmake -S serving -B serving/build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build serving/build
cmake_minimum_required(VERSION 3.24)
project(gvcr_serving LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(SERVING_NATIVE "Optimise for the build machine's CPU (-march=native)" ON)

include(FetchContent)
# Pinned third-party headers (licences: Eigen MPL-2.0, cpp-httplib MIT, nlohmann/json MIT,
# hnswlib Apache-2.0).
FetchContent_Declare(eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72)
FetchContent_Declare(httplib
  GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git GIT_TAG v0.18.3 GIT_SHALLOW TRUE)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_Declare(hnswlib
  GIT_REPOSITORY https://github.com/nmslib/hnswlib.git GIT_TAG v0.8.0 GIT_SHALLOW TRUE)
FetchContent_GetProperties(eigen)
if(NOT eigen_POPULATED)
  FetchContent_Populate(eigen)  # headers only; skip Eigen's own CMake project
endif()
FetchContent_MakeAvailable(json)
FetchContent_GetProperties(httplib)
if(NOT httplib_POPULATED)
  FetchContent_Populate(httplib)
endif()
FetchContent_GetProperties(hnswlib)
if(NOT hnswlib_POPULATED)
  FetchContent_Populate(hnswlib)
endif()

find_package(Threads REQUIRED)

add_library(serving_core STATIC src/model.cc src/index.cc src/batcher.cc)
target_include_directories(serving_core
  PUBLIC src
  SYSTEM PUBLIC ${eigen_SOURCE_DIR} ${hnswlib_SOURCE_DIR} ${httplib_SOURCE_DIR})
target_link_libraries(serving_core PUBLIC nlohmann_json::nlohmann_json Threads::Threads)
target_compile_options(serving_core PUBLIC -Wall -Wextra)
if(SERVING_NATIVE)
  target_compile_options(serving_core PUBLIC -march=native)
endif()

add_executable(serve src/serve.cc)
target_link_libraries(serve PRIVATE serving_core)
add_executable(parity_check src/parity_check.cc)
target_link_libraries(parity_check PRIVATE serving_core)
