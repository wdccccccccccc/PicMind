cmake_minimum_required(VERSION 3.24)
project(ChineseClipTokenizerValidation LANGUAGES CXX)

include(CTest)
include(tokenizer-lock.cmake)
find_package(Python3 3.11.9 EXACT REQUIRED COMPONENTS Interpreter)
find_package(Git REQUIRED)
set(CHINESE_CLIP_SOURCE "" CACHE PATH "Unmodified checkout of OFA-Sys/Chinese-CLIP at ${CHINESE_CLIP_COMMIT}")
if(NOT EXISTS "${CHINESE_CLIP_SOURCE}/cn_clip/clip/vocab.txt")
    message(FATAL_ERROR "Set CHINESE_CLIP_SOURCE to the pinned Chinese-CLIP checkout (${CHINESE_CLIP_COMMIT}).")
endif()
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${CHINESE_CLIP_SOURCE}" rev-parse HEAD
    RESULT_VARIABLE git_result OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT git_result EQUAL 0 OR NOT commit STREQUAL CHINESE_CLIP_COMMIT)
    message(FATAL_ERROR "Expected Chinese-CLIP checkout at ${CHINESE_CLIP_COMMIT}, got ${commit}.")
endif()
set(vocab "${CHINESE_CLIP_SOURCE}/cn_clip/clip/vocab.txt")
file(SHA256 "${vocab}" vocab_hash)
if(NOT vocab_hash STREQUAL CHINESE_CLIP_VOCAB_SHA256)
    message(FATAL_ERROR "Chinese-CLIP vocabulary SHA-256 mismatch (checkout with core.autocrlf=false).")
endif()
configure_file("${vocab}" vocab.txt COPYONLY)

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.hpp"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/generate_unicode.py"
            "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.hpp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/generate_unicode.py"
    VERBATIM)
add_library(chinese_clip_tokenizer STATIC cpp/tokenizer.cpp "${CMAKE_CURRENT_BINARY_DIR}/unicode_tables.hpp")
set_target_properties(chinese_clip_tokenizer PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(chinese_clip_tokenizer PUBLIC cxx_std_17)
target_include_directories(chinese_clip_tokenizer PUBLIC cpp PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
if(MSVC)
    target_compile_options(chinese_clip_tokenizer PRIVATE /utf-8 /W4)
endif()

if(BUILD_TESTING)
    add_executable(chinese_clip_tokenizer_probe tests/tokenizer_probe.cpp)
    target_link_libraries(chinese_clip_tokenizer_probe PRIVATE chinese_clip_tokenizer)
    add_test(NAME chinese_clip_tokenizer_parity
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/tokenizer_parity.py"
                "${CHINESE_CLIP_SOURCE}" "${GIT_EXECUTABLE}" "${CHINESE_CLIP_COMMIT}" "${CHINESE_CLIP_VOCAB_SHA256}"
                "$<TARGET_FILE:chinese_clip_tokenizer_probe>" "${CMAKE_CURRENT_SOURCE_DIR}/tests/queries.json")
    set_tests_properties(chinese_clip_tokenizer_parity PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" TIMEOUT 90)
endif()

option(CHINESE_CLIP_IMAGE_VALIDATION "Build the independent image preprocessing validation" OFF)
option(CHINESE_CLIP_ONNX_VALIDATION "Build the independent ONNX Runtime CPU validation" OFF)
option(CHINESE_CLIP_SEMANTIC "Build the PicMind semantic encoder" OFF)
if(CHINESE_CLIP_SEMANTIC AND (NOT CHINESE_CLIP_IMAGE_VALIDATION OR NOT CHINESE_CLIP_ONNX_VALIDATION))
    message(FATAL_ERROR "CHINESE_CLIP_SEMANTIC requires CHINESE_CLIP_IMAGE_VALIDATION=ON and CHINESE_CLIP_ONNX_VALIDATION=ON.")
endif()
if(CHINESE_CLIP_IMAGE_VALIDATION)
    if((BUILD_TESTING OR CHINESE_CLIP_SEMANTIC) AND NOT TARGET Qt6::Gui)
        find_package(Qt6 6.8.3 EXACT REQUIRED COMPONENTS Core Gui)
    endif()
    add_library(chinese_clip_image_preprocess STATIC cpp/image_preprocess.cpp)
    target_compile_features(chinese_clip_image_preprocess PUBLIC cxx_std_17)
    target_include_directories(chinese_clip_image_preprocess PUBLIC cpp)
    if(MSVC)
        target_compile_options(chinese_clip_image_preprocess PRIVATE /utf-8 /W4 /fp:precise)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(chinese_clip_image_preprocess PRIVATE -fno-fast-math -ffp-contract=off)
    endif()

    if(BUILD_TESTING)
        add_executable(chinese_clip_image_probe tests/image_probe.cpp cpp/image_decode_qt.cpp)
        target_link_libraries(chinese_clip_image_probe PRIVATE chinese_clip_image_preprocess Qt6::Gui)
        if(MSVC)
            target_compile_options(chinese_clip_image_probe PRIVATE /utf-8 /W4)
        endif()
        foreach(mode IN ITEMS raw file)
            add_test(NAME chinese_clip_image_parity_${mode}
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/python/image_parity.py"
                    "${CHINESE_CLIP_SOURCE}" "${GIT_EXECUTABLE}" "${CHINESE_CLIP_COMMIT}" "${CHINESE_CLIP_VOCAB_SHA256}"
                    "$<TARGET_FILE:chinese_clip_image_probe>" "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/data/astronaut.png" "${mode}")
            set_tests_properties(chinese_clip_image_parity_${mode} PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>"
                TIMEOUT 90)
        endforeach()
    endif()
endif()

if(CHINESE_CLIP_ONNX_VALIDATION)
    if(NOT CHINESE_CLIP_IMAGE_VALIDATION)
        message(FATAL_ERROR "CHINESE_CLIP_ONNX_VALIDATION requires CHINESE_CLIP_IMAGE_VALIDATION=ON.")
    endif()
    set(CHINESE_CLIP_ORT_ROOT "" CACHE PATH "Extracted official ONNX Runtime 1.23.2 CPU SDK")
    set(CHINESE_CLIP_MODEL_DIR "" CACHE PATH "Directory containing the exported Chinese-CLIP ONNX models")
    if(NOT CHINESE_CLIP_ORT_ROOT OR NOT EXISTS "${CHINESE_CLIP_ORT_ROOT}/include/onnxruntime_cxx_api.h")
        message(FATAL_ERROR "Set CHINESE_CLIP_ORT_ROOT to the extracted ONNX Runtime 1.23.2 CPU SDK.")
    endif()
    add_library(chinese_clip_ort SHARED IMPORTED GLOBAL)
    if(WIN32)
        if(NOT EXISTS "${CHINESE_CLIP_ORT_ROOT}/lib/onnxruntime.lib" OR
           NOT EXISTS "${CHINESE_CLIP_ORT_ROOT}/lib/onnxruntime.dll")
            message(FATAL_ERROR "CHINESE_CLIP_ORT_ROOT must contain lib/onnxruntime.lib and lib/onnxruntime.dll.")
        endif()
        set_target_properties(chinese_clip_ort PROPERTIES
            IMPORTED_IMPLIB "${CHINESE_CLIP_ORT_ROOT}/lib/onnxruntime.lib"
            IMPORTED_LOCATION "${CHINESE_CLIP_ORT_ROOT}/lib/onnxruntime.dll")
    else()
        find_library(ort_library NAMES onnxruntime PATHS "${CHINESE_CLIP_ORT_ROOT}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)
        set_target_properties(chinese_clip_ort PROPERTIES IMPORTED_LOCATION "${ort_library}")
    endif()
    target_include_directories(chinese_clip_ort INTERFACE "${CHINESE_CLIP_ORT_ROOT}/include")

    add_library(chinese_clip_onnx STATIC cpp/onnx_inference.cpp)
    set_target_properties(chinese_clip_onnx PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(chinese_clip_onnx PUBLIC cxx_std_17)
    target_include_directories(chinese_clip_onnx PUBLIC cpp)
    target_link_libraries(chinese_clip_onnx PUBLIC chinese_clip_ort)
    if(MSVC)
        target_compile_options(chinese_clip_onnx PRIVATE /utf-8 /W4 /fp:precise)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(chinese_clip_onnx PRIVATE -fno-fast-math -ffp-contract=off)
    endif()

    if(CHINESE_CLIP_SEMANTIC)
        add_library(picmind_semantic STATIC ../../src/semantic/semantic_encoder.cpp cpp/image_decode_qt.cpp)
        set_target_properties(picmind_semantic PROPERTIES CXX_EXTENSIONS OFF)
        target_compile_features(picmind_semantic PUBLIC cxx_std_17)
        target_include_directories(picmind_semantic PUBLIC ../../src)
        target_link_libraries(picmind_semantic PRIVATE
            chinese_clip_onnx chinese_clip_tokenizer chinese_clip_image_preprocess Qt6::Gui)
        if(MSVC)
            target_compile_options(picmind_semantic PRIVATE /utf-8 /W4)
        endif()
    endif()

    if(BUILD_TESTING)
        if(NOT CHINESE_CLIP_MODEL_DIR)
            message(FATAL_ERROR "Set CHINESE_CLIP_MODEL_DIR to the directory used for the exported ONNX models.")
        endif()
        add_executable(chinese_clip_onnx_probe tests/onnx_probe.cpp cpp/image_decode_qt.cpp)
        set_target_properties(chinese_clip_onnx_probe PROPERTIES CXX_EXTENSIONS OFF)
        target_link_libraries(chinese_clip_onnx_probe PRIVATE
            chinese_clip_onnx chinese_clip_tokenizer chinese_clip_image_preprocess Qt6::Gui)
        if(MSVC)
            target_compile_options(chinese_clip_onnx_probe PRIVATE /utf-8 /W4 /fp:precise)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(chinese_clip_onnx_probe PRIVATE -fno-fast-math -ffp-contract=off)
        endif()
        set(semantic_probe)
        if(CHINESE_CLIP_SEMANTIC)
            target_compile_definitions(chinese_clip_onnx PUBLIC CHINESE_CLIP_TEST_SESSION_COUNT)
            add_executable(chinese_clip_semantic_test tests/semantic_encoder_test.cpp)
            set_target_properties(chinese_clip_semantic_test PROPERTIES
                CXX_EXTENSIONS OFF RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/semantic-test")
            target_link_libraries(chinese_clip_semantic_test PRIVATE picmind_semantic chinese_clip_onnx Qt6::Core)
            if(MSVC)
                target_compile_options(chinese_clip_semantic_test PRIVATE /utf-8 /W4)
            endif()
            set(semantic_probe "$<TARGET_FILE:chinese_clip_semantic_test>")
        endif()
        add_test(NAME chinese_clip_onnx_parity
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/python/onnx_parity.py"
                "${CHINESE_CLIP_SOURCE}" "${GIT_EXECUTABLE}" "${CHINESE_CLIP_COMMIT}" "${CHINESE_CLIP_VOCAB_SHA256}"
                "${CHINESE_CLIP_MODEL_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/data/astronaut.png"
                "$<TARGET_FILE:chinese_clip_onnx_probe>" ${semantic_probe})
        set_tests_properties(chinese_clip_onnx_parity PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" TIMEOUT 900)
        if(WIN32)
            # Windows searches System32 before PATH; use the pinned DLL beside the probe.
            set(probes chinese_clip_onnx_probe)
            if(CHINESE_CLIP_SEMANTIC)
                list(APPEND probes chinese_clip_semantic_test)
            endif()
            foreach(probe IN LISTS probes)
                add_custom_command(TARGET ${probe} POST_BUILD
                    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                        "$<TARGET_FILE:chinese_clip_ort>" "$<TARGET_FILE_DIR:${probe}>"
                    VERBATIM)
            endforeach()
            set_tests_properties(chinese_clip_onnx_parity PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>")
        endif()
    endif()
endif()
