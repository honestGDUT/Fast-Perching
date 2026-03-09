cmake_minimum_required(VERSION 3.0.2)
project(perception_kcf)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  sensor_msgs
  cv_bridge
  geometry_msgs
  image_transport
  tf
  dynamic_reconfigure
)

# Generate dynamic reconfigure parameters in the 'cfg' folder
generate_dynamic_reconfigure_options(
  cfg/LandpadDet.cfg
)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

catkin_package(
#  INCLUDE_DIRS include
#  LIBRARIES perception_kcf
  CATKIN_DEPENDS roscpp rospy std_msgs sensor_msgs cv_bridge geometry_msgs
#  DEPENDS system_lib
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

add_executable(markers_landpad_det src/markers_landpad_det.cpp)
add_dependencies(markers_landpad_det ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(markers_landpad_det
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  yaml-cpp
)

add_executable(markers_id43_det src/markers_id43_det.cpp)
add_dependencies(markers_id43_det ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(markers_id43_det
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  yaml-cpp
)

catkin_install_python(PROGRAMS
  scripts/tracker_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
