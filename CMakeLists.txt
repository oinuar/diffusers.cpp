cmake_minimum_required(VERSION 3.18)
project("diffusers-cpp" C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

if(MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_definitions(_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C>:/MP>
        $<$<COMPILE_LANGUAGE:C>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/MP>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    )
endif()

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(APPLE)
    function(diffusers_set_macos_rpaths target)
        get_target_property(target_type ${target} TYPE)
        if(target_type STREQUAL "EXECUTABLE")
            set(runtime_paths "@executable_path" "@executable_path/../lib")
        elseif(target_type STREQUAL "SHARED_LIBRARY" OR target_type STREQUAL "MODULE_LIBRARY")
            set(runtime_paths "@loader_path" "@loader_path/../lib")
            set_target_properties(${target} PROPERTIES
                MACOS_RPATH ON
                INSTALL_NAME_DIR "@rpath"
                BUILD_WITH_INSTALL_NAME_DIR ON
            )
        else()
            return()
        endif()

        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "${runtime_paths}"
            INSTALL_RPATH "${runtime_paths}"
            BUILD_WITH_INSTALL_RPATH ON
        )
    endfunction()

    list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/libomp")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED true)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# ---------------------------------------------------------------------------
# GPU backend options (forwarded to ggml)
# ---------------------------------------------------------------------------
option(DIFFUSERS_CUDA          "diffusers: enable CUDA backend"          OFF)
option(DIFFUSERS_HIP           "diffusers: enable HIP/ROCm backend"      OFF)
option(DIFFUSERS_METAL         "diffusers: enable Metal backend"         ${APPLE})
option(DIFFUSERS_VULKAN        "diffusers: enable Vulkan backend"        OFF)
option(DIFFUSERS_OPENCL        "diffusers: enable OpenCL backend"        OFF)
option(DIFFUSERS_SYCL          "diffusers: enable SYCL backend"          OFF)
option(DIFFUSERS_MUSA          "diffusers: enable MUSA backend"          OFF)

if(DIFFUSERS_CUDA)
    message(STATUS "diffusers: enabling CUDA backend")
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
endif()

if(DIFFUSERS_HIP)
    message(STATUS "diffusers: enabling HIP/ROCm backend")
    set(GGML_HIP ON CACHE BOOL "" FORCE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(DIFFUSERS_METAL)
    message(STATUS "diffusers: enabling Metal backend")
    set(GGML_METAL ON CACHE BOOL "" FORCE)
endif()

if(DIFFUSERS_VULKAN)
    message(STATUS "diffusers: enabling Vulkan backend")
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()

if(DIFFUSERS_OPENCL)
    message(STATUS "diffusers: enabling OpenCL backend")
    set(GGML_OPENCL ON CACHE BOOL "" FORCE)
endif()

if(DIFFUSERS_SYCL)
    message(STATUS "diffusers: enabling SYCL backend")
    set(GGML_SYCL ON CACHE BOOL "" FORCE)
    if(WIN32)
        set(SYCL_COMPILE_OPTIONS /fp:precise)
    else()
        set(SYCL_COMPILE_OPTIONS -fp-model=precise)
    endif()
endif()

if(DIFFUSERS_MUSA)
    message(STATUS "diffusers: enabling MUSA backend")
    set(GGML_MUSA ON CACHE BOOL "" FORCE)
endif()

# ---------------------------------------------------------------------------
# ggml dependency
# ---------------------------------------------------------------------------
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
add_subdirectory(ggml)

# ---------------------------------------------------------------------------
# stb dependency
# ---------------------------------------------------------------------------
add_library(stbi INTERFACE)

target_include_directories(stbi INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/stb
)

add_library(stb STATIC
    "src/stb.cpp"
)

target_link_libraries(stb PUBLIC stbi)

# ---------------------------------------------------------------------------
# tokenizers-cpp dependency
# ---------------------------------------------------------------------------
add_subdirectory(
    ${CMAKE_SOURCE_DIR}/tokenizers-cpp
    tokenizers-cpp
)

# ---------------------------------------------------------------------------
# nlohmann/json dependency
# ---------------------------------------------------------------------------
if(NOT TARGET nlohmann_json::nlohmann_json)
    add_subdirectory(json)
endif()


# ---------------------------------------------------------------------------
# diffusers library
# ---------------------------------------------------------------------------

file(GLOB_RECURSE DIFFUSERS_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Image.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/diffusers/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ggml/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/transformers/*.cpp"
)

add_library(diffusers STATIC ${DIFFUSERS_SOURCES})

target_include_directories(diffusers PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_include_directories(diffusers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/test
    ${CMAKE_SOURCE_DIR}/tokenizers-cpp/include
)

target_link_libraries(diffusers PUBLIC ggml stb nlohmann_json::nlohmann_json tokenizers_cpp)

target_compile_features(diffusers PUBLIC c_std_11 cxx_std_17)

if(APPLE)
    diffusers_set_macos_rpaths(diffusers)
endif()

if(DIFFUSERS_SYCL AND DEFINED SYCL_COMPILE_OPTIONS)
    target_compile_options(diffusers PRIVATE ${SYCL_COMPILE_OPTIONS})
endif()

add_executable(diffusers-cli
    src/main.cpp
)

target_include_directories(diffusers-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(diffusers-cli PRIVATE diffusers)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

option(DIFFUSERS_BUILD_TESTS "diffusers: build test utilities" ON)

if(DIFFUSERS_BUILD_TESTS)
    enable_testing()
    find_program(UV_EXECUTABLE uv REQUIRED)

    set(UV_ENV_STAMP ${CMAKE_CURRENT_BINARY_DIR}/uv-env.stamp)

    add_custom_command(
        OUTPUT ${UV_ENV_STAMP}
        COMMAND ${UV_EXECUTABLE} venv --clear --python 3.12
        COMMAND ${UV_EXECUTABLE} pip install -r requirements.txt
        COMMAND ${CMAKE_COMMAND} -E touch ${UV_ENV_STAMP}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/test
        COMMENT "Creating uv test environment"
    )

    add_custom_target(uv-env ALL
        DEPENDS ${UV_ENV_STAMP}
    )

    add_executable(test-tensor-cli
        test/utils/tensor-cli/main.cpp
    )

    target_include_directories(test-tensor-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test-tensor-cli PRIVATE diffusers)

    add_executable(test-nn-cli
        test/utils/nn-cli/main.cpp
    )

    target_include_directories(test-nn-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test-nn-cli PRIVATE diffusers)

    add_executable(test-diffusers-cli
        test/utils/diffusers-cli/main.cpp
    )

    target_include_directories(test-diffusers-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test-diffusers-cli PRIVATE diffusers)

    add_executable(test-qwen3-cli
        test/utils/qwen3-cli/main.cpp
    )

    target_include_directories(test-qwen3-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test-qwen3-cli PRIVATE diffusers)
    
    add_executable(test-flux2-cli
        test/utils/flux2-cli/main.cpp
    )

    target_include_directories(test-flux2-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test-flux2-cli PRIVATE diffusers)

    add_executable(test-minimax-h3-cli
        test/utils/minimax-h3-cli/main.cpp
    )

    target_include_directories(test-minimax-h3-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test-minimax-h3-cli PRIVATE diffusers)

    # Generate an individual ctest entry for each Python test
    file(
        GLOB_RECURSE TEST_FILES
        CONFIGURE_DEPENDS
        RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/test
        ${CMAKE_CURRENT_SOURCE_DIR}/test/src/*.py
    )
    list(FILTER TEST_FILES EXCLUDE REGEX "(/|^)__init__\\.py$")
    list(SORT TEST_FILES)

    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    foreach(TEST_FILE IN LISTS TEST_FILES)
        get_filename_component(TEST_NAME "${TEST_FILE}" NAME_WE)

        # Create a unique test name from the relative path
        string(REPLACE "/" "-" TEST_ID "${TEST_FILE}")
        string(REPLACE "\\" "-" TEST_ID "${TEST_ID}")
        string(REGEX REPLACE "\\.py$" "" TEST_ID "${TEST_ID}")

        if(TEST_FILE MATCHES "^src/ggml/Tensor/")
            set(CLI_TARGET test-tensor-cli)
        elseif(TEST_FILE MATCHES "^src/nn/")
            set(CLI_TARGET test-nn-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/models/transformers/flux2/")
            set(CLI_TARGET test-flux2-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/pipelines/flux2/")
            set(CLI_TARGET test-flux2-cli)
        elseif(TEST_FILE MATCHES "^src/transformers/models/qwen2/")
            set(CLI_TARGET test-qwen3-cli)
        elseif(TEST_FILE MATCHES "^src/transformers/models/qwen3/")
            set(CLI_TARGET test-qwen3-cli)
        elseif(TEST_FILE MATCHES "^src/transformers/models/qwen3_vl/")
            set(CLI_TARGET test-minimax-h3-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/models/transformers/minimax_h3/")
            set(CLI_TARGET test-minimax-h3-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/models/autoencoders/minimax_h3_audio/")
            set(CLI_TARGET test-minimax-h3-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/models/autoencoders/minimax_h3/")
            set(CLI_TARGET test-minimax-h3-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/schedulers/scheduling_minimax_h3/")
            set(CLI_TARGET test-minimax-h3-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/pipelines/minimax_h3/")
            set(CLI_TARGET test-minimax-h3-cli)
        elseif(TEST_FILE MATCHES "^src/diffusers/")
            set(CLI_TARGET test-diffusers-cli)
        else()
            message(FATAL_ERROR "No CLI target for ${TEST_FILE}")
        endif()

        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test/${TEST_FILE}")

        # Discover test methods using Python's AST parser.
        # This does NOT import or execute the test file.
        execute_process(
            COMMAND
                ${Python3_EXECUTABLE} -c [=[
import ast
import sys

path = sys.argv[1]

# Convert:
#   src/diffusers/models/attention_processor/Attention.py
#
# into:
#   src.diffusers.models.attention_processor.Attention
module = path.replace("\\", "/").removesuffix(".py").replace("/", ".")

with open(path, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=path)

for cls in tree.body:
    if not isinstance(cls, ast.ClassDef):
        continue

    for method in cls.body:
        if (
            isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
            and method.name.startswith("test")
        ):
            print(
                method.name
                + "|"
                + module
                + "."
                + cls.name
                + "."
                + method.name
            )
]=]
                "${TEST_FILE}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/test"
            OUTPUT_VARIABLE DISCOVERED_TESTS
            ERROR_VARIABLE DISCOVERY_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE DISCOVERY_RESULT
        )

        if(NOT DISCOVERY_RESULT EQUAL 0)
            message(FATAL_ERROR
                "Failed to discover tests in ${TEST_FILE}:\n"
                "${DISCOVERY_ERROR}"
            )
        endif()

        if(NOT DISCOVERED_TESTS STREQUAL "")
            string(REPLACE "\n" ";" DISCOVERED_TESTS "${DISCOVERED_TESTS}")

            foreach(DISCOVERED_TEST IN LISTS DISCOVERED_TESTS)
                string(REPLACE "|" ";" TEST_INFO "${DISCOVERED_TEST}")

                list(GET TEST_INFO 0 PYTHON_TEST_NAME)
                list(GET TEST_INFO 1 PYTHON_TEST_ID)

                # Extend the file-based CTest name with the Python test name.
                set(INDIVIDUAL_TEST_ID "${TEST_ID}-${PYTHON_TEST_NAME}")

                add_test(
                    NAME "${INDIVIDUAL_TEST_ID}"
                    COMMAND
                        ${UV_EXECUTABLE} run python -m unittest
                        "${PYTHON_TEST_ID}" -v
                )

                set_tests_properties("${INDIVIDUAL_TEST_ID}" PROPERTIES
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/test"
                    ENVIRONMENT "CLI=$<TARGET_FILE:${CLI_TARGET}>;TEST_ID=${INDIVIDUAL_TEST_ID};REPRO_DIR=${CMAKE_BINARY_DIR}/test-repro;PYTHONDONTWRITEBYTECODE=1"
                )
            endforeach()
        endif()
    endforeach()

    message(STATUS "diffusers: tests enabled")
endif()
