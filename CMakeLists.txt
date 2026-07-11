cmake_minimum_required(VERSION 3.10)
project(ExtrinsicOptimization)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find dependencies
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)

# Include directories
include_directories(
    ${CERES_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
    src
)

# Task 1 executable
add_executable(task1_1 src/task1_1.cpp)
target_link_libraries(task1_1 ${CERES_LIBRARIES} Eigen3::Eigen)

# Task 2 executable
add_executable(task1_2 src/task1_2.cpp)
target_link_libraries(task1_2 ${CERES_LIBRARIES} Eigen3::Eigen)

# Put binaries in project root (not build/)
set_target_properties(task1_1 task1_2
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}
)
