cmake_minimum_required(VERSION 3.16)
project(HoughLineTBB VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CXX_FLAGS_DEBUG   "-g -O0")

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

find_package(TBB QUIET)

if(NOT TBB_FOUND)
    find_package(TBB REQUIRED)
endif()


add_executable(hough_detector
    src/main.cpp
    src/image_processing.cpp
    src/sobel.cpp
    src/hough.cpp
)

target_include_directories(hough_detector PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(hough_detector PRIVATE
    ${OpenCV_LIBS}
    TBB::tbb
)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "TBB found: ${TBB_FOUND}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
