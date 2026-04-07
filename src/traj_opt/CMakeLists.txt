cmake_minimum_required(VERSION 3.0.2)
project(traj_opt)

add_compile_options(-std=c++14)
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall")

find_package(Eigen3 REQUIRED)
find_package(catkin REQUIRED COMPONENTS
  roscpp
  vis_utils
  quadrotor_msgs
  mavros_msgs
  nav_msgs
  geometry_msgs
)

catkin_package(
  INCLUDE_DIRS include ${EIGEN3_INCLUDE_DIR}
  LIBRARIES ${PROJECT_NAME}
  CATKIN_DEPENDS roscpp
  DEPENDS EIGEN3
)

include_directories(
  include
  ${EIGEN3_INCLUDE_DIR}
  ${catkin_INCLUDE_DIRS}
)

add_library(${PROJECT_NAME}
  src/${PROJECT_NAME}_perching.cc
)

add_executable(traj_server src/traj_server.cpp)

add_executable(test_traj_node src/test_traj_node.cpp)

add_executable(px4_offboard_mission_node src/px4_offboard_mission_node.cpp)

target_link_libraries(${PROJECT_NAME}
  ${catkin_LIBRARIES}
)

target_link_libraries(traj_server
  ${catkin_LIBRARIES}
  ${PROJECT_NAME}
)

target_link_libraries(test_traj_node
  ${catkin_LIBRARIES}
)

target_link_libraries(px4_offboard_mission_node
  ${catkin_LIBRARIES}
)

# 让 roslaunch 能找到 launch 文件
install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
