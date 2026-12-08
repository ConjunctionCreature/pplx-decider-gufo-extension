# Perplexity's pplx-decider-v1.3 (27B) and pplx-decider-flash-v1.3 decision models as a gufo extension.

# Host part: registration, the model-file check and the request format. It has
# no GPU code, so `gufo diagnose` and the model check work without a GPU.
gufo_extension_target(
  NAME gufo_pplx_decider
  SOURCES src/extension.cpp src/probe.cpp src/protocol.cpp
  LINK_LIBRARIES gufo_ext_runtime
)
# In a build without a GPU, extension.cpp registers the model check alone,
# so gufo can still name the model and say it needs a GPU.
if(TARGET gufo_pplx_decider AND ENGINE_ENABLE_HIP)
  target_compile_definitions(gufo_pplx_decider PRIVATE ENGINE_ENABLE_HIP=1)
endif()

# GPU part: the decision runner, picture reading and the model's layers.
gufo_extension_target(
  NAME gufo_pplx_decider_hip
  SOURCES src/provider.cpp src/runner.cpp src/image.cpp src/locate.cpp
          src/locate_adapter.cpp
  LINK_LIBRARIES gufo_pplx_decider gufo::qwen_family gufo_ext_hip gufo_ext_runtime hip::host
)
gufo_extension_hip_sources(gufo_pplx_decider_hip SOURCES src/engine.hip src/half.hip
  src/vision/encoder.hip src/vision/device_input.hip src/vision/hipblaslt_gemm.hip)
# Our copy of Gufo's picture encoder (src/vision, for Flash) calls hipBLAS and
# hipBLASLt directly.
if(TARGET gufo_pplx_decider_hip)
  target_link_libraries(gufo_pplx_decider_hip PRIVATE roc::hipblas roc::hipblaslt)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/pplx_decider)

# Tests, for `ctest -R '^pplx_decider\.'`. They run the built gufo binary, so there is no test program
# to build. A build without a GPU checks that gufo names the model and says why it can't run it; a GPU
# build runs tests/run.py, which needs the model files (skipped, exit 77, when they aren't given).
if(BUILD_TESTING AND TARGET gufo_pplx_decider)
  if(NOT ENGINE_ENABLE_HIP)
    add_test(NAME pplx_decider.no_gpu
      COMMAND ${CMAKE_COMMAND} -DGUFO=$<TARGET_FILE:gufo> -P "${GUFO_EXTENSION_BUILD_ROOT}/tests/no_gpu.cmake")
    set_tests_properties(pplx_decider.no_gpu PROPERTIES LABELS "cpu;pplx_decider")
  else()
    add_test(NAME pplx_decider.models
      COMMAND sh -c [=[test -n "$PPLX_DECIDER_MODEL" || { echo "set PPLX_DECIDER_MODEL, _MMPROJ and _LOCATE"; exit 77; }
exec python3 "$0" --gufo "$1" --model "$PPLX_DECIDER_MODEL" --mmproj "$PPLX_DECIDER_MMPROJ" --locate "$PPLX_DECIDER_LOCATE"]=]
        "${GUFO_EXTENSION_BUILD_ROOT}/tests/run.py" $<TARGET_FILE:gufo>)
    set_tests_properties(pplx_decider.models PROPERTIES
      LABELS "gpu;hip;pplx_decider;external-model;slow" SKIP_RETURN_CODE 77)
  endif()
endif()
