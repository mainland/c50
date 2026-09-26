cmake_minimum_required(VERSION 3.20)

# Enabling a language defines an empty CMAKE_BUILD_TYPE, so record before
# `project()` whether the user set one. CMake 3.22 and newer also initialize
# the variable from a non-empty environment variable of the same name, but
# only inside `project()`, so check the environment here. Older versions
# ignore the environment variable, and no version uses an empty one.
set(c50_build_type_given OFF)
if(DEFINED CMAKE_BUILD_TYPE)
    set(c50_build_type_given ON)
elseif(CMAKE_VERSION VERSION_GREATER_EQUAL 3.22
       AND NOT "$ENV{CMAKE_BUILD_TYPE}" STREQUAL "")
    set(c50_build_type_given ON)
endif()

project(C50 VERSION 2.07 LANGUAGES C CXX)

# Single-configuration generators compile without optimization when no build
# type is set, which makes the installed library and `c5.0` much slower. Choose
# Release unless the user set a type, including an explicitly empty one.
get_property(c50_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT c50_is_multi_config AND NOT c50_build_type_given)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type, such as Debug or Release" FORCE)
    message(STATUS "Setting the build type to Release, as none was given")
endif()

option(C50_ENABLE_SANITIZERS
       "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

include(CTest)

set(C50_CORE_SOURCES
    src/attwinnow.c
    src/classify.c
    src/confmat.c
    src/construct.c
    src/contin.c
    src/discr.c
    src/formrules.c
    src/formtree.c
    src/getdata.c
    src/getnames.c
    src/global.c
    src/implicitatt.c
    src/info.c
    src/mcost.c
    src/modelfiles.c
    src/p-thresh.c
    src/prune.c
    src/rules.c
    src/ruletree.c
    src/siftrules.c
    src/sort.c
    src/subset.c
    src/trees.c
    src/update.c
    src/utility.c
    src/xval.c
)

set_source_files_properties(${C50_CORE_SOURCES} src/c50.c tests/prediction_probe.c PROPERTIES LANGUAGE CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(c50_cli src/c50.c ${C50_CORE_SOURCES})
set_target_properties(c50_cli PROPERTIES OUTPUT_NAME c5.0)

add_executable(c50_report src/report.c)
set_target_properties(c50_report PROPERTIES OUTPUT_NAME report)

set(C50_TARGETS c50_cli c50_report)

if(BUILD_TESTING)
    add_executable(
        c50_prediction_probe
        tests/prediction_probe.c
        ${C50_CORE_SOURCES}
    )
    target_include_directories(
        c50_prediction_probe
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(
        c50_prediction_probe
        PROPERTIES OUTPUT_NAME prediction-probe
    )
    list(APPEND C50_TARGETS c50_prediction_probe)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    foreach(target IN LISTS C50_TARGETS)
        target_compile_options(${target} PRIVATE -ffloat-store)
    endforeach()
endif()

if(NOT MSVC)
    foreach(target IN LISTS C50_TARGETS)
        target_link_libraries(${target} PRIVATE m)
    endforeach()
endif()

if(C50_ENABLE_SANITIZERS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        foreach(target IN LISTS C50_TARGETS)
            target_compile_options(
                ${target}
                PRIVATE
                    -fsanitize=address,undefined
                    -fno-omit-frame-pointer
                    -fno-sanitize-recover=all
            )
            target_link_options(
                ${target}
                PRIVATE
                    -fsanitize=address,undefined
                    -fno-sanitize-recover=all
            )
        endforeach()
    else()
        message(FATAL_ERROR
                "C50_ENABLE_SANITIZERS requires GCC, Clang, or AppleClang")
    endif()
endif()

if(BUILD_TESTING)
    add_test(
        NAME cli-regression
        COMMAND
            ${CMAKE_COMMAND} -E env
            "C50_BINARY=$<TARGET_FILE:c50_cli>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.sh"
    )
    add_test(
        NAME report-regression
        COMMAND
            ${CMAKE_COMMAND} -E env
            "REPORT_BINARY=$<TARGET_FILE:c50_report>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_report.sh"
    )
    add_test(
        NAME prediction-regression
        COMMAND
            ${CMAKE_COMMAND} -E env
            "C50_BINARY=$<TARGET_FILE:c50_cli>"
            "C50_PREDICTION_BINARY=$<TARGET_FILE:c50_prediction_probe>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_predictions.sh"
    )
endif()
