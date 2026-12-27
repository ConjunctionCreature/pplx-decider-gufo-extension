#ifndef PPLX_DECIDER_LOCATE_HPP_
#define PPLX_DECIDER_LOCATE_HPP_

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// "locate" questions: verbatim spans of the state.
// Follows src/pplx_decider/locate.py in the source/ folder of Perplexity's
// Hugging Face checkpoint.
namespace gufo::models::pplx_decider {

struct LocateRequest {
  std::string state;
  std::string context;  // prompt text before the separator
  std::size_t begin;    // where the state starts in `context`, in characters
  std::vector<std::string> names;
  std::vector<std::string> texts;  // question chunks, without the marker
};

bool IsLocate(const gufo::json::Value& question);
// The request without its locate questions.
gufo::json::Value WithoutLocate(const gufo::json::Value& request);
// Throws std::invalid_argument on a bad request.
LocateRequest ParseLocate(const gufo::json::Value& request);

// Half-open character ranges. A token covers every character it has a byte of.
using CharRange = std::pair<std::size_t, std::size_t>;
// Throws std::invalid_argument unless the pieces spell `text`.
std::vector<CharRange> TokenRanges(std::string_view text,
                                   std::span<const std::string> pieces);

// Inclusive token span.
struct TokenSpan {
  std::size_t first;
  std::size_t last;
  double score;
};
// `offsets` are the tokens' character ranges in `state`.
gufo::json::Value LocateAnswer(std::string_view state,
                               std::span<const CharRange> offsets,
                               std::span<const TokenSpan> spans);

// Reads FP32 tensors one at a time.
class TensorFile {
public:
  explicit TensorFile(const std::filesystem::path& path);
  const gufo::safetensors::Header& header() const { return header_; }
  std::vector<float> Read(const gufo::safetensors::Tensor& tensor);
  std::vector<float> Read(std::string_view name,
                          std::vector<std::uint64_t> shape);

private:
  std::ifstream file_;
  gufo::safetensors::Header header_;
};

// Linear-attention key head geometry shared across host locate code (mirrors
// kKeyHeads and kDim in src/engine.hip).
inline constexpr std::size_t kKeyHeads = 16;
inline constexpr std::size_t kRecurrentHeadDim = 128;

// Order of linear-attention value heads in the GGUF: head `j * 16 + k` is the
// checkpoint's head `k * per_key + j`, where per_key is 3 for the 27B and 2
// for Flash. `data` is [rows, columns]; the heads fill the rows from `first`
// on, or all columns.
std::vector<float> ReorderRows(std::span<const float> data, std::size_t columns,
                               std::size_t first, std::size_t per_key);
std::vector<float> ReorderColumns(std::span<const float> data,
                                  std::size_t columns, std::size_t per_key);

class SpanHead {
public:
  static constexpr std::size_t kWidth = 128;
  static constexpr std::size_t kMaxSpan = 128;
  static constexpr std::size_t kProposals = 128;
  static constexpr double kCutoff = 0.5;

  // `hidden` is the model's width.
  SpanHead(TensorFile& file, std::size_t hidden);
  // The per-token projection, run by the engine: [hidden, 2 * kWidth] and
  // its bias. Row i is ts's row i then te's, so a projected token is its
  // start key, then its end key.
  std::vector<float> TokenWeight() const;
  std::vector<float> TokenBias() const;
  // `document` is each token's projection, [tokens, 2 * kWidth]; each marker
  // is [hidden].
  std::vector<std::vector<TokenSpan>> Predict(
      std::span<const float> document,
      std::span<const std::vector<float>> markers) const;

private:
  struct Linear {
    std::size_t outputs;
    std::size_t hidden;
    std::vector<float> weight;  // [hidden, outputs]
    std::vector<float> bias;
    std::vector<float> Run(std::span<const float> rows) const;
  };
  static Linear Load(TensorFile& file, const std::string& name,
                     std::size_t outputs, std::size_t hidden);

  std::size_t hidden_;
  Linear ts_, te_, qs_, qe_, qp_, thresholds_;
  std::vector<float> width_bias_;
  float start_bias_;
  float end_bias_;
};

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_LOCATE_HPP_
