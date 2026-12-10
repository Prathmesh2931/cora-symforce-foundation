cmake_minimum_required(VERSION 3.16)

project(
    sparser_varpro_prototype
    VERSION 0.1.0
    LANGUAGES CXX
)

add_compile_options(-march=native)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(
    sparser_varpro_se3_coefficients
    src/sparser_varpro_se3_coefficients.cpp
    src/sparser_varpro_se3_graph.cpp
    src/sparser_varpro_se3_translation.cpp
    src/sparser_varpro_se3_reduced.cpp
    src/sparser_varpro_se3_g2o_dataset.cpp
    src/sparser_varpro_se3_manifold.cpp
    src/sparser_varpro_ptcg.cpp
    src/sparser_varpro_se3_rtr.cpp
    src/sparser_varpro_se3_preconditioner.cpp
)

target_include_directories(
    sparser_varpro_se3_coefficients
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

find_path(SUITESPARSE_INCLUDE_DIR cholmod.h PATH_SUFFIXES suitesparse)
find_library(CHOLMOD_LIBRARY cholmod)

target_link_libraries(
    sparser_varpro_se3_coefficients
    PUBLIC
        Eigen3::Eigen
)

if(SUITESPARSE_INCLUDE_DIR AND CHOLMOD_LIBRARY)
    target_include_directories(sparser_varpro_se3_coefficients PUBLIC ${SUITESPARSE_INCLUDE_DIR})
    target_link_libraries(sparser_varpro_se3_coefficients PUBLIC ${CHOLMOD_LIBRARY})
    target_compile_definitions(sparser_varpro_se3_coefficients PUBLIC CORA_HAS_CHOLMOD=1)
endif()

target_compile_options(
    sparser_varpro_se3_coefficients
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

include(CTest)

if(BUILD_TESTING)
    add_executable(
        test_sparser_varpro_se3_coefficients
        tests/test_sparser_varpro_se3_coefficients.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_coefficients
        PRIVATE
            sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_coefficients
        COMMAND test_sparser_varpro_se3_coefficients
    )

    add_executable(
        test_sparser_varpro_se3_graph
        tests/test_sparser_varpro_se3_graph.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_graph
        PRIVATE
            sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_graph
        COMMAND test_sparser_varpro_se3_graph
    )

    add_executable(
        test_sparser_varpro_se3_translation
        tests/test_sparser_varpro_se3_translation.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_translation
        PRIVATE
            sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_translation
        COMMAND test_sparser_varpro_se3_translation
    )

    add_executable(
        test_sparser_varpro_se3_reduced
        tests/test_sparser_varpro_se3_reduced.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_reduced
        PRIVATE
            sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_reduced
        COMMAND test_sparser_varpro_se3_reduced
    )

    add_executable(
        test_sparser_varpro_se3_g2o_dataset
        tests/test_sparser_varpro_se3_g2o_dataset.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_g2o_dataset
        PRIVATE
            sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_g2o_dataset
        COMMAND test_sparser_varpro_se3_g2o_dataset
            "${CMAKE_CURRENT_SOURCE_DIR}/../../data/se3/parking-garage.g2o"
    )

    add_executable(
        test_sparser_varpro_se3_manifold
        tests/test_sparser_varpro_se3_manifold.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_manifold
        PRIVATE sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_manifold
        COMMAND test_sparser_varpro_se3_manifold
    )

    add_executable(
        test_sparser_varpro_se3_rtr
        tests/test_sparser_varpro_se3_rtr.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_rtr
        PRIVATE sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_rtr
        COMMAND test_sparser_varpro_se3_rtr
    )

    add_executable(
        test_sparser_varpro_se3_preconditioner
        tests/test_sparser_varpro_se3_preconditioner.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_preconditioner
        PRIVATE sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_preconditioner
        COMMAND test_sparser_varpro_se3_preconditioner
    )

    add_executable(
        test_sparser_varpro_se3_rank_d
        tests/test_sparser_varpro_se3_rank_d.cpp
    )

    target_link_libraries(
        test_sparser_varpro_se3_rank_d
        PRIVATE sparser_varpro_se3_coefficients
    )

    add_test(
        NAME sparser_varpro_se3_rank_d
        COMMAND test_sparser_varpro_se3_rank_d
            "${CMAKE_CURRENT_SOURCE_DIR}/../../data/se3/parking-garage.g2o"
    )

    add_executable(
        benchmark_sparser_varpro_se3_garage
        benchmarks/benchmark_sparser_varpro_se3_garage.cpp
    )

    target_link_libraries(
        benchmark_sparser_varpro_se3_garage
        PRIVATE sparser_varpro_se3_coefficients
    )

    add_executable(
        benchmark_sparser_varpro_se3_garage_full
        benchmarks/benchmark_sparser_varpro_se3_garage_full.cpp
    )

    target_link_libraries(
        benchmark_sparser_varpro_se3_garage_full
        PRIVATE sparser_varpro_se3_coefficients
    )


    add_executable(
        benchmark_phase2_baselines
        benchmarks/benchmark_phase2_baselines.cpp
    )

    target_include_directories(
        benchmark_phase2_baselines
        PRIVATE
            /usr/include/suitesparse
            /home/prathmesh2931/cora/include
            /home/prathmesh2931/cora/libs/Optimization/include
            /home/prathmesh2931/cora/libs/Preconditioners/Preconditioners/ILDL/include
            /home/prathmesh2931/cora/libs/Preconditioners/Preconditioners/LSChol/include
    )

    target_link_libraries(
        benchmark_phase2_baselines
        PRIVATE
            sparser_varpro_se3_coefficients
            /home/prathmesh2931/cora/build/lib/libCORA.so
            /home/prathmesh2931/cora/build/lib/libILDL.so
            /home/prathmesh2931/cora/build/lib/libLSChol.so
    )

    set_target_properties(
        benchmark_phase2_baselines
        PROPERTIES
            BUILD_RPATH "/home/prathmesh2931/cora/build/lib"
    )

endif()

add_executable(
    benchmark_sparser_varpro_se3_v14
    benchmarks/benchmark_sparser_varpro_se3_v14.cpp
)

target_link_libraries(
    benchmark_sparser_varpro_se3_v14
    PRIVATE sparser_varpro_se3_coefficients
)

add_executable(benchmark_v14_rank_and_baselines
    benchmarks/benchmark_v14_rank_and_baselines.cpp
)
target_link_libraries(benchmark_v14_rank_and_baselines PRIVATE Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
    target_link_libraries(benchmark_v14_rank_and_baselines PRIVATE OpenMP::OpenMP_CXX)
endif()
