cmake_minimum_required(VERSION 3.8)
project(px4_square)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(px4_msgs REQUIRED)

add_executable(offboard_square_node src/offboard_square_node.cpp)
ament_target_dependencies(offboard_square_node rclcpp px4_msgs)

install(TARGETS offboard_square_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/plot_square.py DESTINATION lib/${PROJECT_NAME})

ament_package()
