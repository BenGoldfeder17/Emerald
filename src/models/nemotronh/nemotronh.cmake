# src/models/nemotronh/nemotronh.cmake - Nemotron-H (Cascade-3): kernels, model library, and CPU/GPU parity tests.
add_library(nemotronh_kernels STATIC
  src/models/nemotronh/kernels/mamba2.cu
  src/models/nemotronh/kernels/attn.cu
  src/models/nemotronh/kernels/attn_mma.cu
  src/models/nemotronh/kernels/attn_prompt.cu
  src/models/nemotronh/kernels/glue.cu
  src/models/nemotronh/kernels/draft.cu)
target_include_directories(nemotronh_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nemotronh_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_nemotronh STATIC
  src/models/nemotronh/adapter.cpp
  src/models/nemotronh/pack.cpp
  src/models/nemotronh/experts.cpp
  src/models/nemotronh/model.cpp
  src/models/nemotronh/drafter.cpp
  src/models/nemotronh/drafter_load.cpp
  src/models/nemotronh/prompt.cpp
  src/models/nemotronh/session.cpp
  src/models/nemotronh/session_forward.cpp
  src/models/nemotronh/session_decode.cpp
  src/models/nemotronh/session_prompt.cpp
  src/models/nemotronh/session_state.cpp)
target_include_directories(model_nemotronh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotronh PUBLIC model tokenizer engine_session nemotronh_kernels expert_tier tiers
  session_core kernels kernels_cpu window_gemm prefill_fp8 prefill_fp4 core ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(nemotronh_adapter_test tests/models/nemotronh/adapter_test.cpp)
  target_include_directories(nemotronh_adapter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer ${_gpu_include_directories})
  target_link_libraries(nemotronh_adapter_test PRIVATE model_nemotronh model_file grammar ${_gpu_runtime_target})
  basalt_cpu_test(NAME nemotronh_adapter COMMAND nemotronh_adapter_test)

  add_executable(nemotronh_kernels_parity tests/models/nemotronh/kernels_parity.cpp)
  target_include_directories(nemotronh_kernels_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(nemotronh_kernels_parity PRIVATE nemotronh_kernels kernels kernels_cpu prefill_fp4 ggml_quants
    ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_kernels_parity COMMAND nemotronh_kernels_parity)

  add_executable(nemotronh_attn_prompt_test tests/models/nemotronh/attn_prompt_test.cpp)
  target_link_libraries(nemotronh_attn_prompt_test PRIVATE nemotronh_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_attn_prompt COMMAND nemotronh_attn_prompt_test)
  set_tests_properties(nemotronh_attn_prompt PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  add_executable(nemotronh_forward_test tests/models/nemotronh/forward_test.cpp)
  target_include_directories(nemotronh_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotronh_forward_test PRIVATE model_nemotronh model_file ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_forward COMMAND nemotronh_forward_test)
  set_tests_properties(nemotronh_forward PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(nemotronh_drafter_test tests/models/nemotronh/drafter_test.cpp)
  target_include_directories(nemotronh_drafter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotronh_drafter_test PRIVATE model_nemotronh model_file ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_drafter COMMAND nemotronh_drafter_test)
  set_tests_properties(nemotronh_drafter PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
