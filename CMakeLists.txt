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

add_executable(picmind_visual_benchmark EXCLUDE_FROM_ALL benchmarks/visual_benchmark.cpp)
target_compile_definitions(picmind_visual_benchmark PRIVATE NOMINMAX PSAPI_VERSION=1)
target_link_libraries(picmind_visual_benchmark PRIVATE picmind_visual_search Psapi)

add_custom_target(deploy
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/dist/$<CONFIG>"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:PicMind>" "${CMAKE_BINARY_DIR}/dist/$<CONFIG>/"
    COMMAND "$<TARGET_FILE:Qt6::windeployqt>" --dir "${CMAKE_BINARY_DIR}/dist/$<CONFIG>" --no-translations
            "${CMAKE_BINARY_DIR}/dist/$<CONFIG>/$<TARGET_FILE_NAME:PicMind>"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:opencv_world>" "${CMAKE_BINARY_DIR}/dist/$<CONFIG>/"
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

    set_tests_properties(gallery_import gallery_ui thumbnail_restart PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>;PATH=path_list_prepend:$<TARGET_FILE_DIR:opencv_world>"
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen;QT_FORCE_STDERR_LOGGING=1"
        TIMEOUT 30)
endif()
