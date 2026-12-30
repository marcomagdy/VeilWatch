cmake_minimum_required(VERSION 3.16...3.25)
project(veilwatch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VEILWATCH_SANITIZE "Build with sanitizers" OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui dnn)
find_package(Threads REQUIRED)

if(WIN32)
  set(PLATFORM_DIR src/windows)
else()
  set(PLATFORM_DIR src/posix)
endif()

add_executable(veilwatch
  src/main.cpp
  src/config.cpp
  src/detector.cpp
  src/model.cpp
  src/schedule.cpp
  src/source.cpp
  ${PLATFORM_DIR}/action.cpp
  ${PLATFORM_DIR}/platform.cpp
)

target_include_directories(veilwatch PRIVATE src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(veilwatch PRIVATE ${OpenCV_LIBS} Threads::Threads)

# Keeps the binary in the build folder with Visual Studio too, not in a Debug/ or Release/ subfolder.
set_target_properties(veilwatch PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")

if(MSVC)
  # CMake turns exceptions on by default. Take that out before turning them off.
  string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  # C4530: the standard library has handlers that are unused with exceptions off.
  target_compile_options(veilwatch PRIVATE /EHs-c- /GR- /W4 /wd4530 /permissive- /utf-8)
  target_compile_definitions(veilwatch PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(veilwatch PRIVATE -fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic)
endif()

# OpenCV throws when it reads a damaged model. This one file catches that.
# Catching by type needs RTTI as well.
if(MSVC)
  set_source_files_properties(src/model.cpp PROPERTIES COMPILE_OPTIONS "/EHsc;/GR")
else()
  set_source_files_properties(src/model.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions;-frtti")
endif()

if(VEILWATCH_SANITIZE)
  if(MSVC)
    # MSVC has AddressSanitizer only. It cannot be combined with /RTC1 or incremental linking.
    string(REPLACE "/RTC1" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
    target_compile_options(veilwatch PRIVATE /fsanitize=address)
    target_link_options(veilwatch PRIVATE /INCREMENTAL:NO)
  else()
    target_compile_options(veilwatch PRIVATE
      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(veilwatch PRIVATE -fsanitize=address,undefined)
  endif()
endif()
