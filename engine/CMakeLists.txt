cmake_minimum_required(VERSION 3.16)
project(yodia_engine C)

set(CMAKE_C_STANDARD 11)

add_library(yodia_engine STATIC
  src/math/exact/exact_stub.c
  src/math/estimate/estimate_stub.c
  src/math/verify/verify_stub.c
  src/math/hierarchy/hierarchy_stub.c
  src/math/quality/quality_stub.c
  src/math/pipeline_matmul.c
  src/math/calibrate_sketch.c
  src/math/residual/decdec.c
  src/runtime/runtime_stub.c
  src/runtime/ye_hook.c
  src/optimizer/optimizer_stub.c
  src/exclusive/exclusive_stub.c
)

target_include_directories(yodia_engine PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(yodia_engine PUBLIC m)

add_executable(ye_bench_skeleton benches/bench_skeleton.c)
target_link_libraries(ye_bench_skeleton PRIVATE yodia_engine)

add_executable(ye_bench_sketch benches/bench_sketch.c)
target_link_libraries(ye_bench_sketch PRIVATE yodia_engine)

add_executable(ye_bench_pipeline benches/bench_pipeline.c)
target_link_libraries(ye_bench_pipeline PRIVATE yodia_engine)

add_executable(ye_prefetch tools/ye_prefetch.c)

add_executable(ye_bench_hook benches/bench_ye_hook.c)
target_link_libraries(ye_bench_hook PRIVATE yodia_engine)

add_executable(ye_bench_decdec benches/bench_decdec.c)
target_link_libraries(ye_bench_decdec PRIVATE yodia_engine)
