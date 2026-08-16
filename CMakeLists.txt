cmake_minimum_required(VERSION 3.21)

project(test_ort_trt_rtx LANGUAGES CXX)

if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# These defaults match the local SDK layout. They may be overridden with -D.
set(OPENCV_ROOT "E:/ENVs/opencv-4.12.0" CACHE PATH "OpenCV installation root")
set(ONNXRUNTIME_ROOT "E:/ENVs/onnxruntime-1.29.0" CACHE PATH "ONNX Runtime installation root")

set(OpenCV_DIR "${OPENCV_ROOT}/build" CACHE PATH "Directory containing OpenCVConfig.cmake")
# Force this derived cache entry to follow ONNXRUNTIME_ROOT when switching SDKs.
set(onnxruntime_DIR "${ONNXRUNTIME_ROOT}/lib/cmake/onnxruntime" CACHE PATH
    "Directory containing onnxruntimeConfig.cmake" FORCE)

# ORT 1.29 packages the runtime DLLs in bin; older packages put them in lib.
set(ONNXRUNTIME_RUNTIME_DIR "${ONNXRUNTIME_ROOT}/bin")
if(NOT EXISTS "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime.dll")
    set(ONNXRUNTIME_RUNTIME_DIR "${ONNXRUNTIME_ROOT}/lib")
endif()

find_package(OpenCV 4.12 REQUIRED COMPONENTS core imgcodecs imgproc)
if(EXISTS "${onnxruntime_DIR}/onnxruntimeConfig.cmake")
    find_package(onnxruntime CONFIG REQUIRED)
else()
    # Official GPU ZIP releases do not include a CMake package config.
    set(ONNXRUNTIME_DLL "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime.dll")
    add_library(onnxruntime::onnxruntime SHARED IMPORTED GLOBAL)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_IMPLIB "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
        IMPORTED_LOCATION "${ONNXRUNTIME_DLL}"
        INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_ROOT}/include")
endif()

add_executable(test_trt_rtx src/main.cpp)
target_link_libraries(test_trt_rtx PRIVATE onnxruntime::onnxruntime ${OpenCV_LIBS})
target_compile_definitions(test_trt_rtx PRIVATE
    ORT_TRT_RTX_PROVIDER_DLL="onnxruntime_providers_nv_tensorrt_rtx.dll")

if(MSVC)
    target_compile_options(test_trt_rtx PRIVATE /W4 /permissive- /EHsc)
endif()

# TensorRT-RTX is a dynamically registered EP. Copy it, its TensorRT-RTX
# dependencies, ORT, and OpenCV dependencies beside the executable so it can
# be run directly from the build directory.
# ORT 1.29 puts its core and execution-provider DLLs in bin; copy that runtime
# beside the executable so it can run directly from the build directory.
file(GLOB ORT_RTX_RUNTIME_DLLS CONFIGURE_DEPENDS
    "${ONNXRUNTIME_RUNTIME_DIR}/*.dll"
    "${ONNXRUNTIME_ROOT}/lib/*.dll")
set(WORKSPACE_DIR "${CMAKE_SOURCE_DIR}/workspace")
add_custom_command(TARGET test_trt_rtx POST_BUILD
    # Copy runtime DLLs beside the executable in build/Release.
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:test_trt_rtx>
        $<TARGET_FILE_DIR:test_trt_rtx>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ORT_RTX_RUNTIME_DLLS}
        $<TARGET_FILE_DIR:test_trt_rtx>
    # Mirror the exe and all DLLs into the workspace folder.
    COMMAND ${CMAKE_COMMAND} -E make_directory "${WORKSPACE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:test_trt_rtx>
        "${WORKSPACE_DIR}/"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:test_trt_rtx>
        ${ORT_RTX_RUNTIME_DLLS}
        "${WORKSPACE_DIR}/"
    COMMAND_EXPAND_LISTS
    COMMENT "Copying runtimes to build output and workspace/")
