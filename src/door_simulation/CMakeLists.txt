cmake_minimum_required(VERSION 3.8)
project(door_simulation)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch models worlds
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/z1_stow_holder.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
