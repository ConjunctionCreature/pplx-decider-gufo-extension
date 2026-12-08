# pplx-decider-v1.3 (Perplexity's 27B decision model) as a gufo extension.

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

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/pplx_decider)
