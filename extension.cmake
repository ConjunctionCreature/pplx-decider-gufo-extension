# Perplexity's pplx-decider-v1.3 (27B) and pplx-decider-flash-v1.3 decision models as a gufo extension.

# Host part: registration, the model-file check, request parsing, picture
# resizing and locate span helpers. None of these use the GPU, so `gufo
# diagnose`, the model check and the CPU unit tests work without HIP.
gufo_extension_target(
  NAME gufo_pplx_decider
  SOURCES src/extension.cpp src/probe.cpp src/protocol.cpp src/image.cpp
          src/locate.cpp
  LINK_LIBRARIES gufo_ext_core gufo_ext_runtime
)
# In a build without a GPU, extension.cpp registers the model check alone,
# so gufo can still name the model and say it needs a GPU.
if(TARGET gufo_pplx_decider AND ENGINE_ENABLE_HIP)
  target_compile_definitions(gufo_pplx_decider PRIVATE ENGINE_ENABLE_HIP=1)
endif()

# GPU part: the decision runner, locate adapter upload and the model's layers.
gufo_extension_target(
  NAME gufo_pplx_decider_hip
  SOURCES src/provider.cpp src/runner.cpp src/locate_adapter.cpp
  LINK_LIBRARIES gufo_pplx_decider gufo::qwen_family gufo_ext_hip gufo_ext_runtime hip::host
)
gufo_extension_hip_sources(gufo_pplx_decider_hip SOURCES src/engine.hip src/half.hip src/w4a4.hip
  src/vision/encoder.hip src/vision/device_input.hip src/vision/hipblaslt_gemm.hip)
# Our copy of Gufo's picture encoder (src/vision, for Flash) calls hipBLAS and
# hipBLASLt directly.
if(TARGET gufo_pplx_decider_hip)
  target_link_libraries(gufo_pplx_decider_hip PRIVATE roc::hipblas roc::hipblaslt)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/pplx_decider)

# Pure-CPU unit tests for request parsing, locate helpers, image resizing and
# probing. Built only when BUILD_TESTING is on (a gufo source build).
gufo_extension_target(
  NAME gufo_pplx_decider_test
  SOURCES tests/unit_test.cpp
  LINK_LIBRARIES gufo_pplx_decider gufo_ext_core gufo_ext_runtime
)
if(TARGET gufo_pplx_decider_test)
  add_test(NAME pplx_decider.unit
    COMMAND $<TARGET_FILE:gufo_pplx_decider_test>)
  set_tests_properties(pplx_decider.unit PROPERTIES LABELS "cpu;pplx_decider")
endif()

# GPU tests for the int4 kernels against exact CPU math; seconds, no model.
gufo_extension_target(
  NAME gufo_pplx_decider_w4a4_test
  SOURCES tests/w4a4_test.cpp
  LINK_LIBRARIES gufo_pplx_decider_hip hip::host
)
if(TARGET gufo_pplx_decider_w4a4_test)
  add_test(NAME pplx_decider.w4a4
    COMMAND $<TARGET_FILE:gufo_pplx_decider_w4a4_test>)
  set_tests_properties(pplx_decider.w4a4 PROPERTIES LABELS "gpu;hip;pplx_decider")
endif()

# GPU tests for the 16-bit kernels; seconds, no model.
gufo_extension_target(
  NAME gufo_pplx_decider_half_test
  SOURCES tests/half_test.cpp
  LINK_LIBRARIES gufo_pplx_decider_hip gufo_ext_core gufo_ext_runtime hip::host
)
if(TARGET gufo_pplx_decider_half_test)
  add_test(NAME pplx_decider.half
    COMMAND $<TARGET_FILE:gufo_pplx_decider_half_test>)
  set_tests_properties(pplx_decider.half PROPERTIES LABELS "gpu;hip;pplx_decider")
endif()

# End-to-end tests, for `ctest -R '^pplx_decider\.'`. A build without a GPU
# checks that gufo names the model and says why it can't run it; a GPU build
# runs tests/run.py, which needs the model files (skipped, exit 77, without).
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
