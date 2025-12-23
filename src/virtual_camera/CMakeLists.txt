cmake_minimum_required(VERSION 3.0.2)
project(virtual_camera)

add_compile_options(-std=c++14)
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall")

find_package(catkin REQUIRED COMPONENTS
  roscpp
  tf2
  tf2_ros
  tf2_geometry_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  visualization_msgs
)

catkin_package()

include_directories(
  ${catkin_INCLUDE_DIRS}
)

add_executable(virtual_camera_node src/virtual_camera_node.cpp)
target_link_libraries(virtual_camera_node ${catkin_LIBRARIES})
add_dependencies(virtual_camera_node ${catkin_EXPORTED_TARGETS})
