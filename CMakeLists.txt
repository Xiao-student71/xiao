cmake_minimum_required(VERSION 3.16)
project(autoaim_contingency CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

add_executable(test_app main.cpp)
target_include_directories(test_app PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_app PRIVATE ${OpenCV_LIBS})
target_link_libraries(test_app Eigen3::Eigen)

