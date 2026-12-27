// Copied from Gufo f81a286 (MIT, Copyright (c) 2026 gufo contributors), file
// src/families/qwen/vision/device_input.hpp, cut to what the engine uses.
// Changes: namespace; public <gufo/ext/...> includes; no continuation hooks,
// cancellation or byte count; and it reads pictures through PictureEncoder,
// so the 27B can keep Gufo's encoder while Flash uses our copy.
#ifndef PPLX_DECIDER_VISION_DEVICE_INPUT_HPP_
#define PPLX_DECIDER_VISION_DEVICE_INPUT_HPP_

#include <hip/hip_runtime.h>

#include <gufo/ext/families/qwen/hip_common/rope.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <memory>
#include <vector>

#include "picture_encoder.hpp"

namespace gufo::models::pplx_decider::vision_copy {

using qwen::vision::DeviceRope;
using qwen::vision::Prompt;
using qwen::vision::RopeLayout;

// Per-engine image inputs.
class DeviceInput {
public:
  DeviceInput() = default;
  ~DeviceInput();
  DeviceInput(const DeviceInput&) = delete;
  DeviceInput& operator=(const DeviceInput&) = delete;
  void Configure(std::shared_ptr<const Prompt> prompt,
                 std::shared_ptr<const PictureEncoder> encoder,
                 hipStream_t stream);
  void RestoreLayout(const RopeLayout& layout, hipStream_t stream);
  void Inject(float* hidden, std::uint32_t position, std::uint32_t count,
              std::uint32_t width, std::uint32_t hc, hipStream_t stream);
  [[nodiscard]] const DeviceRope* rope() const noexcept { return descriptor_; }
  [[nodiscard]] const RopeLayout& layout() const noexcept { return layout_; }

private:
  RopeLayout layout_;
  std::shared_ptr<const Prompt> prompt_;
  std::shared_ptr<const PictureEncoder> encoder_;
  std::vector<PictureEncoder::Rows> embeddings_;
  DeviceRope* descriptor_{nullptr};
  std::int32_t* positions_{nullptr};
  std::size_t capacity_{0};
  // Set while RestoreLayout writes; a throw leaves it set, so the next call
  // redoes the work instead of trusting layout_ and a freed descriptor.
  bool stale_{false};
};

}  // namespace gufo::models::pplx_decider::vision_copy
#endif
