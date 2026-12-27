#ifndef PPLX_DECIDER_PROTOCOL_HPP_
#define PPLX_DECIDER_PROTOCOL_HPP_

#include <cstddef>
#include <gufo/ext/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Prompt text and answers of pplx-decider protocol 4.
// Follows src/pplx_decider/protocol.py in the source/ folder of Perplexity's
// Hugging Face checkpoint.
namespace gufo::models::pplx_decider {

inline constexpr std::string_view kMarker = "<|fim_suffix|>";
inline constexpr std::string_view kSeparator = "<|fim_middle|>";
inline constexpr std::size_t kMaxOptions = 255;
inline constexpr std::size_t kMaxQuestions = 128;
inline constexpr std::size_t kMaxImages = 16;

struct Question {
  std::string name;
  std::string type;
  std::vector<std::string> keys;
  // Each option's description, as given (score levels are echoed back in the
  // answer's legend). A choice option is "key: description".
  std::vector<gufo::json::Value> legend;
  // Text of the question chunk, without the marker.
  std::string text;
};

// Answer code of option `index`, from the checkpoint's list.
std::string Code(std::size_t index);

// Replaces the control words the reference neutralizes (plus any `extra` words)
// with full-width brackets in one linear pass. Each word in `extra` must start
// with "<|" and hold no other "<". Other control words (such as <|im_start|>
// and <|locate|>) pass through, as in the reference.
std::string Neutralize(std::string_view text,
                       std::span<const std::string_view> extra = {});

// A question name quoted as Python's repr() quotes it, so refusal reasons read
// exactly as the reference's do.
std::string Quote(const std::string& name);

// The reference's reason for a question that cannot fit in `limit` tokens,
// naming gufo's --context where the reference names max_length.
std::string TooLong(const std::string& name, std::size_t tokens,
                    std::size_t limit);

// Text before the separator, with `images` image placeholders. Throws
// std::invalid_argument on a bad request.
std::string ContextText(const gufo::json::Value& request, std::size_t images);
std::vector<Question> ParseQuestions(const gufo::json::Value& request);
// The prompt text up to the images or the state.
std::string ContextOpening();

// Half-open ranges of questions, one per sequence, for the isolated layout:
// one sequence unless it exceeds `limit` tokens, then halves of the questions,
// each with the whole context. Throws std::invalid_argument naming a question
// that does not fit alone.
struct Range {
  std::size_t begin;
  std::size_t end;
};
std::vector<Range> SplitQuestions(std::size_t context_tokens,
                                  std::span<const std::size_t> chunk_tokens,
                                  std::span<const Question> questions,
                                  std::size_t limit);

// The images of a request, in order. 'images' must be absent or a list of
// data URLs, as in the reference.
std::vector<std::string> ImageUrls(const gufo::json::Value& request);

// The answer to one question, from the model's score for each option.
gufo::json::Value Answer(const Question& question,
                         std::span<const float> logits, double temperature);

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_PROTOCOL_HPP_
