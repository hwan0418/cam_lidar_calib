cmake_minimum_required(VERSION 3.16)
project(nif_cam_extrinsic_tuner VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcutils REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
# Iridescence: deps_install.sh puts it under ./.deps; a system install
# (/usr/local, /opt/iridescence) is found as a fallback.
set(_tuner_deps "${CMAKE_CURRENT_SOURCE_DIR}/.deps/iridescence")
list(APPEND CMAKE_PREFIX_PATH "${_tuner_deps}" "/opt/iridescence")
find_package(Iridescence REQUIRED)
find_package(yaml-cpp REQUIRED)

# No GTSAM / gtsam_points / PCL / glim: the tuner never used them.
find_package(PkgConfig REQUIRED)
pkg_check_modules(SQLITE3 REQUIRED sqlite3)

add_executable(cam_extrinsic_tuner src/cam_extrinsic_tuner.cpp)
target_compile_definitions(cam_extrinsic_tuner PRIVATE
  TUNER_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")
target_include_directories(cam_extrinsic_tuner PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${EIGEN3_INCLUDE_DIR}
  ${SQLITE3_INCLUDE_DIRS}
)
target_link_libraries(cam_extrinsic_tuner
  Boost::program_options
  ${OpenCV_LIBRARIES}
  Iridescence::Iridescence
  yaml-cpp
  ${SQLITE3_LIBRARIES}
)
ament_target_dependencies(cam_extrinsic_tuner
  rclcpp
  rcutils
  sensor_msgs
)

set_target_properties(cam_extrinsic_tuner PROPERTIES
  BUILD_RPATH   "${_tuner_deps}/lib;/opt/iridescence/lib"
  INSTALL_RPATH "${_tuner_deps}/lib;/opt/iridescence/lib")

install(TARGETS cam_extrinsic_tuner DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

ament_package()
