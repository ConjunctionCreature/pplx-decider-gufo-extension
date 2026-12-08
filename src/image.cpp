#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gufo::models::pplx_decider {
namespace {

using gufo::core::Image;

constexpr double kCell = 32;  // sides are multiples of this
constexpr double kMinPixels = 65536;
constexpr double kMaxPixels = 1638400;
constexpr double kMaxAspect = 200;    // longest side / shortest side
constexpr int kChannels = 3;          // RGB
constexpr double kPixelCenter = 0.5;  // a pixel's middle, from its left edge

// Keys' bicubic curve with a = -0.5, as PyTorch uses.
constexpr double kA = -0.5;
double Cubic(double x) {
  x = std::abs(x);
  if (x < 1)
    return (((kA + 2) * x - (kA + 3)) * x * x) + 1;
  if (x < 2)
    return (((((kA * x) - (5 * kA)) * x) + (8 * kA)) * x) - (4 * kA);
  return 0;
}

// Swaps rows with columns, unchanged otherwise.
Image Turn(const Image& in) {
  Image out{in.height, in.width, std::vector<std::uint8_t>(in.pixels.size())};
  for (std::size_t y = 0; y < in.height; ++y)
    for (std::size_t x = 0; x < in.width; ++x)
      for (std::size_t c = 0; c < kChannels; ++c)
        out.pixels[(((x * in.height) + y) * kChannels) + c] =
            in.pixels[(((y * in.width) + x) * kChannels) + c];
  return out;
}

// Which input pixels make output pixel i, and how much each counts.
struct Taps {
  std::size_t begin = 0;
  std::vector<double> weights;
};

// One set of taps per output pixel, for shrinking or growing `from` pixels
// to `to`. When shrinking, the curve is stretched so every input pixel counts
// (antialiasing). Each set of weights sums to 1.
std::vector<Taps> MakeTaps(std::uint32_t from, std::uint32_t to) {
  const double scale = static_cast<double>(from) / to;
  const double stretch = std::max(scale, 1.0);
  std::vector<Taps> out(to);
  for (std::uint32_t i = 0; i < to; ++i) {
    const double center = (i + kPixelCenter) * scale;
    const int begin =
        std::max(0, static_cast<int>(center - (2 * stretch) + 0.5));
    const int end = std::min(static_cast<int>(from),
                             static_cast<int>(center + (2 * stretch) + 0.5));
    double sum = 0;
    for (int j = begin; j < end; ++j) {
      out[i].weights.push_back(Cubic((j + kPixelCenter - center) / stretch));
      sum += out[i].weights.back();
    }
    for (double& w : out[i].weights)
      w /= sum;
    out[i].begin = static_cast<std::size_t>(begin);
  }
  return out;
}

// PyTorch rounds the weights to 16-bit whole numbers, using as many fraction
// bits as fit for the largest weight, up to 22.
int FractionBits(const std::vector<Taps>& taps) {
  constexpr int kMaxBits = 22;
  constexpr int kLimit = 1 << 15;  // largest 16-bit signed value, plus 1
  double largest = 0;
  for (const Taps& t : taps)
    for (const double w : t.weights)
      largest = std::max(largest, w);
  int bits = 0;
  while (bits < kMaxBits &&
         static_cast<int>(0.5 + (largest * (1 << (bits + 1)))) < kLimit)
    ++bits;
  return bits;
}

// Resizes the width to `size` and swaps rows with columns, so that calling it
// twice resizes both sides.
Image ResizeAndTurn(const Image& in, std::uint32_t size) {
  if (size == in.width)
    return Turn(in);
  const std::vector<Taps> taps = MakeTaps(in.width, size);
  const int bits = FractionBits(taps);
  Image out{
      in.height, size,
      std::vector<std::uint8_t>(std::size_t{size} * in.height * kChannels)};
  for (std::size_t i = 0; i < size; ++i) {
    std::vector<std::int64_t> rounded;
    for (const double w : taps[i].weights)
      rounded.push_back(
          static_cast<std::int64_t>((w * (1 << bits)) + (w < 0 ? -0.5 : 0.5)));
    for (std::size_t y = 0; y < in.height; ++y)
      for (std::size_t c = 0; c < kChannels; ++c) {
        std::int64_t sum = std::int64_t{1} << bits >> 1;  // rounds the shift
        for (std::size_t j = 0; j < rounded.size(); ++j)
          sum += in.pixels[(((y * in.width) + taps[i].begin + j) * kChannels) +
                           c] *
                 rounded[j];
        out.pixels[(((i * in.height) + y) * kChannels) + c] =
            static_cast<std::uint8_t>(
                std::clamp<std::int64_t>(sum >> bits, 0, UINT8_MAX));
      }
  }
  return out;
}

}  // namespace

Image Resize(const Image& image) {
  const double h = image.height;
  const double w = image.width;
  if (image.pixels.empty() || std::max(h, w) > kMaxAspect * std::min(h, w))
    throw std::invalid_argument("invalid image dimensions or aspect ratio");
  // nearbyint rounds halves to even, as Python does.
  double height = std::nearbyint(h / kCell) * kCell;
  double width = std::nearbyint(w / kCell) * kCell;
  if (height * width > kMaxPixels) {
    const double shrink = std::sqrt(h * w / kMaxPixels);
    height = std::max(kCell, std::floor(h / shrink / kCell) * kCell);
    width = std::max(kCell, std::floor(w / shrink / kCell) * kCell);
  } else if (height * width < kMinPixels) {
    const double grow = std::sqrt(kMinPixels / (h * w));
    height = std::ceil(h * grow / kCell) * kCell;
    width = std::ceil(w * grow / kCell) * kCell;
  }
  return ResizeAndTurn(ResizeAndTurn(image, static_cast<std::uint32_t>(width)),
                       static_cast<std::uint32_t>(height));
}

}  // namespace gufo::models::pplx_decider
