// Lets the 27B keep Gufo's picture encoder while Flash uses our copy. No HIP
// headers, so host-only files can hold one.
#ifndef PPLX_DECIDER_VISION_PICTURE_ENCODER_HPP_
#define PPLX_DECIDER_VISION_PICTURE_ENCODER_HPP_

#include <cstdint>
#include <gufo/ext/families/qwen/vision/encoder.hpp>
#include <memory>
#include <utility>
#include <variant>

#include "encoder.hpp"

namespace gufo::models::pplx_decider::vision_copy {

// One of the two picture encoders: Gufo's (the 27B) or our copy (Flash).
class PictureEncoder {
public:
  explicit PictureEncoder(std::shared_ptr<qwen::vision::Encoder> gufo)
      : encoder_(std::move(gufo)) {}
  explicit PictureEncoder(std::shared_ptr<Encoder> copy)
      : encoder_(std::move(copy)) {}
  // The rows of one picture, kept alive by `owner`.
  struct Rows {
    std::shared_ptr<const void> owner;
    const float* data{nullptr};
    std::uint32_t rows{0};
    std::uint32_t width{0};
  };
  [[nodiscard]] Rows Encode(const core::Image& image) const;

private:
  std::variant<std::shared_ptr<qwen::vision::Encoder>, std::shared_ptr<Encoder>>
      encoder_;
};

}  // namespace gufo::models::pplx_decider::vision_copy
#endif
