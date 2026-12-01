# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# EXPERIMENTAL. "GGML" device: runs .gguf models on a ggml backend (Vulkan / CPU / ...). The GGUF
# frontend's native builder describes the model as a graph of GGML ops; the plugin emits it as
# ggml graphs at compile time. Only this component links ggml.

if(NOT ENABLE_GGML_PLUGIN)
    return()
endif()

if(NOT ENABLE_OV_GGUF_FRONTEND)
    message(FATAL_ERROR "ENABLE_GGML_PLUGIN requires ENABLE_OV_GGUF_FRONTEND: the GGUF frontend builds the model graphs")
endif()

# ggml is resolved once, centrally, by thirdparty/ggml (found or downloaded) -- see
# thirdparty/dependencies.cmake. By this point ggml::ggml and ggml::ggml-base exist.
if(NOT TARGET ggml::ggml)
    message(FATAL_ERROR "openvino_ggml_plugin requires ggml; thirdparty/ggml did not provide it")
endif()

set(TARGET_NAME openvino_ggml_plugin)

file(GLOB SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
file(GLOB HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp)

ov_add_plugin(NAME ${TARGET_NAME}
              DEVICE_NAME "GGML"
              SOURCES ${SOURCES} ${HEADERS}
              VERSION_DEFINES_FOR src/plugin.cpp
              ADD_CLANG_FORMAT)

target_link_libraries(${TARGET_NAME} PRIVATE openvino::frontend::gguf openvino::util ggml::ggml ggml::ggml-base)

set_target_properties(${TARGET_NAME} PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# Keep the statically linked ggml symbols private inside the plugin.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(${TARGET_NAME} PRIVATE "-Wl,--exclude-libs,ALL")
elseif(APPLE)
    target_link_options(${TARGET_NAME} PRIVATE "-Wl,-unexported_symbol,_ggml_*")
endif()
