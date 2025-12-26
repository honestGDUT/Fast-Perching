cmake_minimum_required(VERSION 3.0.2)
project(fov_detection)

add_compile_options(-std=c++14)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  nav_msgs
  geometry_msgs
  std_msgs
  visualization_msgs
  tf2
  tf2_ros
  tf2_eigen
)

find_package(Eigen3 REQUIRED)

catkin_package(
  CATKIN_DEPENDS roscpp nav_msgs geometry_msgs std_msgs visualization_msgs tf2 tf2_ros tf2_eigen
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)

add_executable(down_fov_detector_node src/down_fov_detector_node.cpp)

target_link_libraries(down_fov_detector_node
  ${catkin_LIBRARIES}
)

add_dependencies(down_fov_detector_node ${catkin_EXPORTED_TARGETS})
