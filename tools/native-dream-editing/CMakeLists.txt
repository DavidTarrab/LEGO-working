cmake_minimum_required(VERSION 3.20)
# Reuse the pinned compact CUDA implementation and compiler settings unchanged.
include("${CMAKE_CURRENT_SOURCE_DIR}/../native-dream-optimized/CMakeLists.txt")
set_target_properties(lego-dream-optimized PROPERTIES OUTPUT_NAME "lego-dream-editor")
add_executable(lego-dream-edit-protocol-test "${LEGO_GENERATED_SOURCE}/DreamEditProtocolTest.cpp")
target_compile_features(lego-dream-edit-protocol-test PRIVATE cxx_std_17)
target_include_directories(lego-dream-edit-protocol-test PRIVATE "${LEGO_LLAMA_SOURCE}/vendor")
set_target_properties(lego-dream-edit-protocol-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${LEGO_BINARY_DIR}")
