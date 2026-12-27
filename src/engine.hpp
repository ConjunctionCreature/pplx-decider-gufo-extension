#ifndef PPLX_DECIDER_ENGINE_HPP_
#define PPLX_DECIDER_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "vision/picture_encoder.hpp"

namespace gufo::models::pplx_decider {

// What a locate pass returns, row after row.
struct LocateRows {
  std::vector<float> projections;  // [rows, SetLocateHead's outputs]
  std::vector<float> markers;      // [rows, Width()]
};

// Runs the model once over a whole prompt. Keeps the weights, work buffers
// and the current pictures; nothing from one prompt reaches the next.
class Engine {
public:
  // `encoder` reads pictures; null for text only.
  Engine(std::shared_ptr<const gufo::core::GgufReader> reader,
         std::shared_ptr<const vision_copy::PictureEncoder> encoder,
         std::size_t max_tokens);
  ~Engine();
  // The pictures in the prompts that follow; null for none.
  void SetImages(
      std::shared_ptr<const gufo::models::qwen::vision::Prompt> images);
  // Scores of the tokens `wanted` after the last prompt token.
  std::vector<float> Scores(std::span<const std::uint32_t> prompt,
                            std::span<const std::uint32_t> wanted);
  // Perplexity's isolated layout: the prompt is the context, then each
  // question. `ends` holds the context's end, then each question's end. The
  // context sees every token, each question sees the context and itself, and
  // each question is numbered as if it came right after the context. One list
  // of scores per question, from its last token.
  std::vector<std::vector<float>> IsolatedScores(
      std::span<const std::uint32_t> prompt,
      std::span<const std::uint32_t> ends,
      std::span<const std::uint32_t> wanted);
  // The model's hidden width (5120 for the 27B, 2560 for Flash), its layer
  // count, and its recurrent value heads per key head.
  std::size_t Width() const;
  std::size_t Layers() const;
  std::size_t ValuesPerKey() const;
  std::size_t Vocab() const;
  // A locate pass: the isolated layout with the locate adapter. For each row
  // in `document`, the span head's outputs; for each row in `markers`, the
  // last hidden state after the final norm, Width() numbers. Call
  // SetLocateHead first.
  LocateRows Locate(std::span<const std::uint32_t> prompt,
                    std::span<const std::uint32_t> ends,
                    std::span<const std::size_t> document,
                    std::span<const std::size_t> markers);
  // The span head's per-token projection: `weight` is [Width(), outputs]
  // and `bias` is [outputs].
  void SetLocateHead(std::span<const float> weight,
                     std::span<const float> bias);
  // The locate adapter: B times A changes the named GGUF weight. A is
  // [rank][inputs] and B is [outputs][rank], in FP32; they are kept in BF16.
  void AddLora(const std::string& tensor, std::span<const float> a,
               std::span<const float> b, std::size_t rank);
  // The trained embedding of the locate marker token.
  void SetLocateEmbedding(std::uint32_t token, std::span<const float> row);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_ENGINE_HPP_
