cmake_minimum_required(VERSION 3.16)
project(veilwatch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
find_package(Threads REQUIRED)

add_executable(veilwatch
  src/main.cpp
  src/config.cpp
  src/detector.cpp
  src/schedule.cpp
  src/source.cpp
  src/action.cpp
)

target_compile_options(veilwatch PRIVATE -fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic)
target_include_directories(veilwatch PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(veilwatch PRIVATE ${OpenCV_LIBS} Threads::Threads)
