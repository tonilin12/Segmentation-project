
cmake_minimum_required(VERSION 3.21)

project(project00 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find OpenCV
find_package(OpenCV CONFIG REQUIRED COMPONENTS
        core
        flann
)

# Create executable
add_executable(project00
        main.cpp

        SphereDetection/SphereDetection.cpp
        SphereDetection/SphereDetection.h

        PlaneDetection/PlaneDetection.cpp
        PlaneDetection/PlaneDetection.h

        PLYWriter/PLYWriter.cpp
        PLYWriter/PLYWriter.h

        PCDReader/PCDReader.cpp
        PCDReader/PCDReader.h
)

# Include directories
target_include_directories(project00 PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# Link libraries
target_link_libraries(project00 PRIVATE
        ${OpenCV_LIBS}
)
