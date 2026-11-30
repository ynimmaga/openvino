# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# EXPERIMENTAL, OFF by default. Executes GGUF models on a ggml backend (Vulkan / CPU / CUDA /
# Metal) by replaying a graph topology dumped offline from llama.cpp.
#
# ggml is an EXTERNAL, SEPARATELY VERSIONED dependency (github.com/ggml-org/ggml, MIT). It is a
# standalone CMake project that exports ggml-config.cmake, so llama.cpp is NOT required and does
# not enter the dependency graph. Point -DGGML_DIR at an existing install, or let FetchContent
# pull the pinned tag.
#
# Only this component links ggml.

set(TARGET_NAME openvino_ggml_cgraph_loader)

# ggml is resolved once, centrally, by thirdparty/ggml (found or downloaded) -- see
# thirdparty/dependencies.cmake. By this point ggml::ggml and ggml::ggml-base exist.
if(NOT TARGET ggml::ggml)
    message(FATAL_ERROR "openvino_ggml_cgraph_loader requires ggml; thirdparty/ggml did not provide it")
endif()

add_library(${TARGET_NAME} SHARED src/model.cpp src/cgraph_loader.cpp)

target_include_directories(${TARGET_NAME}
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    # nlohmann/json parses the cgraph artifact; already vendored for the ONNX frontend.
    PRIVATE ${CMAKE_SOURCE_DIR}/thirdparty/json/nlohmann_json/single_include)

target_link_libraries(${TARGET_NAME}
    PRIVATE openvino::runtime openvino::runtime::dev openvino::core::dev openvino::util
            ggml::ggml ggml::ggml-base)

set_target_properties(${TARGET_NAME} PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# Keep statically linked ggml symbols private inside the loader shared library.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(${TARGET_NAME} PRIVATE "-Wl,--exclude-libs,ALL")
elseif(APPLE)
    target_link_options(${TARGET_NAME} PRIVATE "-Wl,-unexported_symbol,_ggml_*")
endif()

ov_add_clang_format_target(${TARGET_NAME}_clang FOR_TARGETS ${TARGET_NAME})

install(TARGETS ${TARGET_NAME}
        RUNTIME DESTINATION ${OV_CPACK_RUNTIMEDIR} COMPONENT ${OV_CPACK_COMP_CORE}
        LIBRARY DESTINATION ${OV_CPACK_LIBRARYDIR} COMPONENT ${OV_CPACK_COMP_CORE})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/openvino
        DESTINATION ${OV_CPACK_INCLUDEDIR} COMPONENT ${OV_CPACK_COMP_CORE_DEV})
