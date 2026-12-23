# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(mistral5_kernels STATIC src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/moe_ring.cu src/models/mistral5/kernels/peer.cu
  src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/streams.cu src/models/mistral5/kernels/vision.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC vision_cuda ${_gpu_runtime_target})   # the image encoder's attention
set_target_properties(mistral5_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the indexer's block-scaled mma
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/pack.cpp src/models/mistral5/model.cpp
  src/models/mistral5/prompt.cpp src/models/mistral5/prompt_files.cpp src/models/mistral5/experts.cpp src/models/mistral5/expert_stage.cpp src/models/mistral5/peer_direct.cpp src/models/mistral5/session.cpp src/models/mistral5/session_decode.cpp
  src/models/mistral5/session_forward.cpp src/models/mistral5/session_mtp.cpp src/models/mistral5/session_batch.cpp src/models/mistral5/session_state.cpp
  src/models/mistral5/session_prompt.cpp
  src/models/mistral5/vision.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC model tokenizer spec engine_session mistral5_kernels expert_tier tiers session_core kernels
  kernels_cpu prefill_mxfp8 core vision_core vision_pinned cublas_library ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity src/models/mistral5/kernels/kernels_parity.cpp
    src/models/mistral5/kernels/bench_mma_peak.cu)
  set_target_properties(mistral5_kernels_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  add_executable(mistral5_sdsa_parity src/models/mistral5/kernels/sdsa_parity.cpp)
  target_include_directories(mistral5_sdsa_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_sdsa_parity PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_sdsa_parity COMMAND mistral5_sdsa_parity)
  add_executable(mistral5_ram_experts_parity src/models/mistral5/kernels/ram_experts_parity.cpp
    src/models/mistral5/expert_stage.cpp)
  target_include_directories(mistral5_ram_experts_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(mistral5_ram_experts_parity PRIVATE mistral5_kernels kernels core ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_ram_experts_parity COMMAND mistral5_ram_experts_parity)
  add_executable(mistral5_peer_exchange_parity src/models/mistral5/kernels/peer_exchange_parity.cpp)
  target_include_directories(mistral5_peer_exchange_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_peer_exchange_parity PRIVATE mistral5_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_peer_exchange_parity COMMAND mistral5_peer_exchange_parity)
  set_tests_properties(mistral5_peer_exchange_parity PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(mistral5_prompt_plan_test src/models/mistral5/prompt_plan_test.cpp)
  target_include_directories(mistral5_prompt_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME mistral5_prompt_plan_test COMMAND mistral5_prompt_plan_test)
  add_executable(mistral5_vision_test src/models/mistral5/vision_test.cpp)
  target_link_libraries(mistral5_vision_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_vision_test COMMAND mistral5_vision_test)
  # the encoder's weights in RAM against weights read as they are needed (a pack, GPU)
  add_executable(mistral5_vision_weights_test tests/models/mistral5/vision_weights_test.cpp)
  target_link_libraries(mistral5_vision_weights_test PRIVATE model_mistral5)
  basalt_gpu_test(NAME mistral5_vision_weights_test COMMAND mistral5_vision_weights_test)
  set_tests_properties(mistral5_vision_weights_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # a prompt read with another session's windows inside its passes, on a small pack of its own (integrated GPU)
  add_executable(mistral5_read_beside_windows_test tests/models/mistral5/read_beside_windows_test.cpp)
  target_link_libraries(mistral5_read_beside_windows_test PRIVATE model_mistral5)
  basalt_gpu_test(NAME mistral5_read_beside_windows_test COMMAND mistral5_read_beside_windows_test)
  set_tests_properties(mistral5_read_beside_windows_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  add_executable(mistral5_vision_parity src/models/mistral5/vision_parity.cpp)
  target_link_libraries(mistral5_vision_parity PRIVATE model_mistral5)
endif()
