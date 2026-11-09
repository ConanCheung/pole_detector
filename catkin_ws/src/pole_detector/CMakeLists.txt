cmake_minimum_required(VERSION 3.0.2)
project(pole_detector)

find_package(catkin REQUIRED)

catkin_package()

###########
## Install
###########

# Python node script + geometry module -> package bin directory
# (rosrun pole_detector pole_detector_node.py; the node imports pole_geometry)
install(PROGRAMS
  scripts/pole_detector_node.py
  scripts/pole_geometry.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# Launch files and parameters -> package share directory
install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
