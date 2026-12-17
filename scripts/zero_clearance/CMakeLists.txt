cmake_minimum_required(VERSION 3.22)
project(openarm_guide_check LANGUAGES CXX)
find_package(moveit_core REQUIRED)
add_executable(guide_check check.cpp)
target_compile_features(guide_check PRIVATE cxx_std_20)
target_link_libraries(guide_check PRIVATE
    moveit_core::moveit_planning_scene moveit_core::moveit_robot_state
    moveit_core::moveit_robot_model moveit_core::moveit_collision_detection_fcl)
