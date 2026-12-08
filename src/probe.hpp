#ifndef PPLX_DECIDER_PROBE_HPP_
#define PPLX_DECIDER_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::pplx_decider {

// A pplx-decider 27B protocol 4 GGUF file with noncausal attention.
[[nodiscard]] bool Probe(std::string_view model_root);
[[nodiscard]] bool Resolve(std::string_view model_root, std::string* error);

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_PROBE_HPP_
