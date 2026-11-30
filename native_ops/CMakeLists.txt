cmake_minimum_required(VERSION 3.16)
project(aura_native_ops VERSION 0.1.0 LANGUAGES CXX)

option(AURA_NATIVE_OPS_BUILD_TESTS "Build native ABI tests" ON)

add_library(aura_native_ops SHARED src/abi.cc)
target_compile_features(aura_native_ops PUBLIC cxx_std_17)
target_include_directories(aura_native_ops
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_definitions(aura_native_ops PRIVATE AURA_NATIVE_OPS_BUILD)
set_target_properties(aura_native_ops PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  VERSION ${PROJECT_VERSION}
  SOVERSION 0
)

if(AURA_NATIVE_OPS_BUILD_TESTS)
  enable_testing()
  add_executable(aura_native_ops_abi_test tests/abi_test.cc)
  target_compile_features(aura_native_ops_abi_test PRIVATE cxx_std_17)
  target_link_libraries(aura_native_ops_abi_test PRIVATE aura_native_ops)
  add_test(NAME aura_native_ops_abi_test COMMAND aura_native_ops_abi_test)
endif()

include(GNUInstallDirs)
install(TARGETS aura_native_ops
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
