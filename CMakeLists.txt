cmake_minimum_required(VERSION 3.24)
project(PicMind VERSION 0.1.0 LANGUAGES CXX)

if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "PicMind requires an MSVC Windows x64 toolchain.")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(/utf-8 /W4)

find_package(Qt6 6.8.3 EXACT REQUIRED COMPONENTS Core Gui Widgets Sql Concurrent)

add_library(picmind_library STATIC src/library/library.cpp)
target_link_libraries(picmind_library PUBLIC Qt6::Gui Qt6::Sql)
target_include_directories(picmind_library PUBLIC src)

add_library(picmind_semantic_store STATIC src/db/semantic_vector_store.cpp)
target_link_libraries(picmind_semantic_store PUBLIC picmind_library)

add_library(picmind_semantic_search_core STATIC src/search/semantic_search.cpp)
target_link_libraries(picmind_semantic_search_core PUBLIC picmind_semantic_store)

option(PICMIND_SEMANTIC_BACKFILL "Build the optional ONNX Runtime semantic backfill command" OFF)
option(PICMIND_SEMANTIC_SEARCH "Build the optional ONNX Runtime semantic search command" OFF)
option(PICMIND_SEMANTIC_BENCHMARK "Build the optional Exact/HNSW semantic benchmark" OFF)
option(PICMIND_SEMANTIC_UI "Enable Exact Chinese semantic search in the Qt gallery" OFF)
if(PICMIND_SEMANTIC_BACKFILL OR PICMIND_SEMANTIC_SEARCH OR PICMIND_SEMANTIC_BENCHMARK OR PICMIND_SEMANTIC_UI)
    set(chinese_clip_binary_dir "${CMAKE_CURRENT_BINARY_DIR}/chinese_clip")
    function(picmind_add_chinese_clip)
        set(BUILD_TESTING OFF)
        set(CHINESE_CLIP_IMAGE_VALIDATION ON)
        set(CHINESE_CLIP_ONNX_VALIDATION ON)
        set(CHINESE_CLIP_SEMANTIC ON)
        add_subdirectory(validation/chinese_clip "${chinese_clip_binary_dir}")
    endfunction()
    picmind_add_chinese_clip()

    function(picmind_copy_ort_runtime target)
        if(WIN32)
            # Use the pinned SDK DLL rather than any system-wide ONNX Runtime.
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "$<TARGET_FILE:chinese_clip_ort>" "$<TARGET_FILE_DIR:${target}>"
                VERBATIM)
        endif()
    endfunction()
endif()

if(PICMIND_SEMANTIC_BACKFILL)
    add_executable(picmind_semantic_backfill src/semantic/semantic_backfill_main.cpp)
    target_link_libraries(picmind_semantic_backfill PRIVATE picmind_semantic_store picmind_semantic)
    picmind_copy_ort_runtime(picmind_semantic_backfill)
endif()

if(PICMIND_SEMANTIC_SEARCH)
    add_executable(picmind_semantic_search src/semantic/semantic_search_main.cpp)
    set_target_properties(picmind_semantic_search PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/semantic-search")
    target_link_libraries(picmind_semantic_search PRIVATE picmind_semantic_search_core picmind_semantic)
    picmind_copy_ort_runtime(picmind_semantic_search)
endif()

if(PICMIND_SEMANTIC_BENCHMARK)
    set(PICMIND_HNSWLIB_INCLUDE_DIR "" CACHE PATH "Path containing hnswlib 0.8.0 headers")
    if(NOT EXISTS "${PICMIND_HNSWLIB_INCLUDE_DIR}/hnswlib/hnswlib.h")
        message(FATAL_ERROR "Set PICMIND_HNSWLIB_INCLUDE_DIR to the extracted hnswlib 0.8.0 directory.")
    endif()
    add_executable(picmind_semantic_benchmark benchmarks/semantic_benchmark.cpp)
    target_include_directories(picmind_semantic_benchmark SYSTEM PRIVATE "${PICMIND_HNSWLIB_INCLUDE_DIR}")
    target_compile_definitions(picmind_semantic_benchmark PRIVATE PSAPI_VERSION=1)
    target_link_libraries(picmind_semantic_benchmark PRIVATE picmind_semantic_search_core picmind_semantic Psapi)
    picmind_copy_ort_runtime(picmind_semantic_benchmark)
endif()

find_package(OpenCV 4.11.0 EXACT REQUIRED COMPONENTS core imgproc)
add_library(picmind_visual STATIC src/imaging/visual_features.cpp)
target_link_libraries(picmind_visual PUBLIC picmind_library PRIVATE ${OpenCV_LIBS})

add_library(picmind_feature_store STATIC src/db/feature_store.cpp)
target_link_libraries(picmind_feature_store PUBLIC picmind_visual)

add_library(picmind_visual_search STATIC src/search/visual_search.cpp src/search/duplicate_search.cpp)
target_link_libraries(picmind_visual_search PUBLIC picmind_feature_store)

add_library(picmind_ui STATIC src/ui/main_window.cpp)
target_link_libraries(picmind_ui PUBLIC picmind_visual_search Qt6::Widgets Qt6::Concurrent)

add_executable(PicMind WIN32 src/app/main.cpp)
target_link_libraries(PicMind PRIVATE picmind_ui)

if(PICMIND_SEMANTIC_UI)
    target_compile_definitions(picmind_ui PUBLIC PICMIND_SEMANTIC_UI=1)
    target_link_libraries(picmind_ui PRIVATE picmind_semantic_search_core picmind_semantic)
    picmind_copy_ort_runtime(PicMind)
    set(picmind_deploy_ort COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:chinese_clip_ort>" "${CMAKE_BINARY_DIR}/dist/$<CONFIG>/")
endif()

add_executable(picmind_visual_benchmark EXCLUDE_FROM_ALL benchmarks/visual_benchmark.cpp)
target_compile_definitions(picmind_visual_benchmark PRIVATE NOMINMAX PSAPI_VERSION=1)
target_link_libraries(picmind_visual_benchmark PRIVATE picmind_visual_search Psapi)

add_custom_target(deploy
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/dist/$<CONFIG>"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:PicMind>" "${CMAKE_BINARY_DIR}/dist/$<CONFIG>/"
    COMMAND "$<TARGET_FILE:Qt6::windeployqt>" --dir "${CMAKE_BINARY_DIR}/dist/$<CONFIG>" --no-translations
            "${CMAKE_BINARY_DIR}/dist/$<CONFIG>/$<TARGET_FILE_NAME:PicMind>"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:opencv_world>" "${CMAKE_BINARY_DIR}/dist/$<CONFIG>/"
    ${picmind_deploy_ort}
    DEPENDS PicMind
    VERBATIM)

include(CTest)
if(BUILD_TESTING)
    add_executable(picmind_import_test tests/import_test.cpp)
    target_link_libraries(picmind_import_test PRIVATE picmind_library)
    add_test(NAME gallery_import COMMAND picmind_import_test)
    add_executable(picmind_gallery_ui_test tests/gallery_ui_test.cpp)
    target_link_libraries(picmind_gallery_ui_test PRIVATE picmind_ui)
    add_test(NAME gallery_ui COMMAND picmind_gallery_ui_test)
    add_executable(picmind_thumbnail_restart_test tests/thumbnail_restart_test.cpp)
    target_link_libraries(picmind_thumbnail_restart_test PRIVATE picmind_ui)
    add_test(NAME thumbnail_restart COMMAND picmind_thumbnail_restart_test)
    if(PICMIND_SEMANTIC_UI)
        picmind_copy_ort_runtime(picmind_gallery_ui_test)
        picmind_copy_ort_runtime(picmind_thumbnail_restart_test)
    endif()

    add_executable(picmind_visual_features_test tests/visual_features_test.cpp)
    target_link_libraries(picmind_visual_features_test PRIVATE picmind_visual ${OpenCV_LIBS})
    add_test(NAME visual_phash COMMAND picmind_visual_features_test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/astronaut.png")
    add_executable(picmind_hsv_features_test tests/hsv_features_test.cpp)
    target_link_libraries(picmind_hsv_features_test PRIVATE picmind_visual ${OpenCV_LIBS})
    add_test(NAME visual_hsv COMMAND picmind_hsv_features_test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/astronaut.png")
    set_tests_properties(visual_hsv PROPERTIES ENVIRONMENT "QT_FORCE_STDERR_LOGGING=1")
    add_executable(picmind_feature_store_test tests/feature_store_test.cpp)
    target_link_libraries(picmind_feature_store_test PRIVATE picmind_feature_store)
    add_test(NAME feature_store COMMAND picmind_feature_store_test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/astronaut.png")
    set_tests_properties(feature_store PROPERTIES ENVIRONMENT "QT_FORCE_STDERR_LOGGING=1")
    add_executable(picmind_visual_search_test tests/visual_search_test.cpp)
    target_link_libraries(picmind_visual_search_test PRIVATE picmind_visual_search)
    add_test(NAME visual_search COMMAND picmind_visual_search_test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/astronaut.png")
    set_tests_properties(visual_search PROPERTIES ENVIRONMENT "QT_FORCE_STDERR_LOGGING=1")
    add_executable(picmind_duplicate_search_test tests/duplicate_search_test.cpp)
    target_link_libraries(picmind_duplicate_search_test PRIVATE picmind_visual_search)
    add_test(NAME duplicate_search COMMAND picmind_duplicate_search_test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/astronaut.png")
    set_tests_properties(duplicate_search PROPERTIES ENVIRONMENT "QT_FORCE_STDERR_LOGGING=1")
    set_tests_properties(visual_phash visual_hsv feature_store visual_search duplicate_search PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>;PATH=path_list_prepend:$<TARGET_FILE_DIR:opencv_world>"
        TIMEOUT 30)

    add_executable(picmind_semantic_vector_store_test tests/semantic_vector_store_test.cpp)
    target_link_libraries(picmind_semantic_vector_store_test PRIVATE picmind_semantic_store)
    add_test(NAME semantic_vector_store COMMAND picmind_semantic_vector_store_test)
    set_tests_properties(semantic_vector_store PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>"
        TIMEOUT 30)

    if(PICMIND_SEMANTIC_BACKFILL AND CHINESE_CLIP_MODEL_DIR)
        add_executable(picmind_semantic_vector_store_real_test tests/semantic_vector_store_test.cpp)
        set_target_properties(picmind_semantic_vector_store_real_test PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/semantic-real-test")
        target_compile_definitions(picmind_semantic_vector_store_real_test PRIVATE PICMIND_TEST_REAL_SEMANTIC=1)
        target_link_libraries(picmind_semantic_vector_store_real_test PRIVATE picmind_semantic_store picmind_semantic)
        picmind_copy_ort_runtime(picmind_semantic_vector_store_real_test)
        add_test(NAME semantic_vector_store_real COMMAND picmind_semantic_vector_store_real_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/astronaut.png" "${CHINESE_CLIP_MODEL_DIR}"
            "${chinese_clip_binary_dir}/vocab.txt")
        set_tests_properties(semantic_vector_store_real PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>"
            TIMEOUT 900)
    endif()

    add_executable(picmind_semantic_search_test tests/semantic_search_test.cpp)
    target_link_libraries(picmind_semantic_search_test PRIVATE picmind_semantic_search_core)
    add_test(NAME semantic_search COMMAND picmind_semantic_search_test)
    set_tests_properties(semantic_search PROPERTIES
        ENVIRONMENT "QT_FORCE_STDERR_LOGGING=1"
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>"
        TIMEOUT 30)

    if(PICMIND_SEMANTIC_SEARCH AND CHINESE_CLIP_MODEL_DIR AND IS_DIRECTORY "${CHINESE_CLIP_MODEL_DIR}")
        add_executable(picmind_semantic_search_real_test tests/semantic_search_test.cpp)
        set_target_properties(picmind_semantic_search_real_test PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/semantic-search-real-test")
        target_compile_definitions(picmind_semantic_search_real_test PRIVATE PICMIND_TEST_REAL_SEMANTIC=1)
        target_link_libraries(picmind_semantic_search_real_test PRIVATE picmind_semantic_search_core picmind_semantic)
        add_dependencies(picmind_semantic_search_real_test picmind_semantic_search)
        picmind_copy_ort_runtime(picmind_semantic_search_real_test)
        if(PICMIND_SEMANTIC_BENCHMARK)
            add_dependencies(picmind_semantic_search_real_test picmind_semantic_benchmark)
            set(semantic_benchmark_test_arg "$<TARGET_FILE:picmind_semantic_benchmark>")
        endif()
        add_test(NAME semantic_search_real COMMAND picmind_semantic_search_real_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/astronaut.png" "${CHINESE_CLIP_MODEL_DIR}"
            "${chinese_clip_binary_dir}/vocab.txt" "$<TARGET_FILE:picmind_semantic_search>" ${semantic_benchmark_test_arg})
        set_tests_properties(semantic_search_real PROPERTIES
            ENVIRONMENT "QT_FORCE_STDERR_LOGGING=1"
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>"
            TIMEOUT 900)
    endif()

    set_tests_properties(gallery_import gallery_ui thumbnail_restart PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>;PATH=path_list_prepend:$<TARGET_FILE_DIR:opencv_world>"
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen;QT_FORCE_STDERR_LOGGING=1"
        TIMEOUT 30)
endif()
