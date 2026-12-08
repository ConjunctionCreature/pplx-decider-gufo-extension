#ifndef PPLX_DECIDER_IMAGE_HPP_
#define PPLX_DECIDER_IMAGE_HPP_

#include <gufo/ext/image.hpp>

namespace gufo::models::pplx_decider {

// Resizes a picture as Perplexity's processor does: sides are multiples of 32,
// 65,536 to 1,638,400 pixels, PyTorch's antialiased 8-bit bicubic.
// gufo's own ResizeImage does the same but has a fixed, higher upper limit.
gufo::core::Image Resize(const gufo::core::Image& image);

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_IMAGE_HPP_
