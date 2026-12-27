#ifndef PPLX_DECIDER_PROBE_HPP_
#define PPLX_DECIDER_PROBE_HPP_

#include <cstdint>
#include <string>
#include <string_view>

namespace gufo::models::pplx_decider {

// qwen35.embedding_length of the two models this extension runs.
inline constexpr std::uint64_t kWidth27B = 5120;    // pplx-decider-v1.3
inline constexpr std::uint64_t kWidthFlash = 2560;  // pplx-decider-flash-v1.3

// A pplx-decider-v1.3 or pplx-decider-flash-v1.3 GGUF file: the
// joint-chunked-readout-v1 protocol, noncausal attention.
[[nodiscard]] bool Probe(std::string_view model_root);
[[nodiscard]] bool Resolve(std::string_view model_root, std::string* error);

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_PROBE_HPP_
