cmake_minimum_required(VERSION 3.16)
project(RobustDecisionTreeBnb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra -Wpedantic")

include_directories(include)

add_library(robust_tree_lib STATIC
    src/dataset.cpp
    src/tree.cpp
    src/split_finder.cpp
    src/robust_tree.cpp
    src/exact_eval.cpp
    src/gbdt.cpp
)

add_executable(run_benchmarks
    src/main.cpp
)
target_link_libraries(run_benchmarks PRIVATE robust_tree_lib)

add_executable(benchmark_cod_rna
    src/benchmark_cod_rna.cpp
)
target_link_libraries(benchmark_cod_rna PRIVATE robust_tree_lib)

add_executable(benchmark_gbdt
    src/benchmark_gbdt.cpp
)
target_link_libraries(benchmark_gbdt PRIVATE robust_tree_lib)

enable_testing()

add_executable(test_correctness
    tests/test_correctness.cpp
)
target_link_libraries(test_correctness PRIVATE robust_tree_lib)
add_test(NAME TestCorrectness COMMAND test_correctness)

add_executable(test_robust_eval
    tests/test_robust_eval.cpp
)
target_link_libraries(test_robust_eval PRIVATE robust_tree_lib)
add_test(NAME TestRobustEval COMMAND test_robust_eval)

add_executable(test_gbdt_correctness
    tests/test_gbdt_correctness.cpp
)
target_link_libraries(test_gbdt_correctness PRIVATE robust_tree_lib)
add_test(NAME TestGBDTCorrectness COMMAND test_gbdt_correctness)
