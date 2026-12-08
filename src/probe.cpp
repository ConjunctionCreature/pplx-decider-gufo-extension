#include "probe.hpp"

#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>

namespace gufo::models::pplx_decider {

bool Probe(std::string_view model_root) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(model_root, ec))
    return false;
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenFile(std::string(model_root), &error);
  if (!reader)
    return false;
  // 5120 is pplx-decider-v1.3 (27B), 2560 pplx-decider-flash-v1.3.
  const auto width =
      reader->GetMetadataUint64("qwen35.embedding_length").value_or(0);
  return reader->GetMetadataString("general.architecture") == "qwen35" &&
         (width == 5120 || width == 2560) &&
         reader->GetMetadataString("qwen35.decision.type") == "pplx-decider" &&
         reader->GetMetadataString("pplx_decider.protocol") ==
             "joint-chunked-readout-v1" &&
         !reader->GetMetadataBool("qwen35.attention.causal").value_or(true);
}

bool Resolve(std::string_view model_root, std::string* error) {
  if (Probe(model_root))
    return true;
  if (error)
    *error = "not a pplx-decider GGUF: " + std::string(model_root);
  return false;
}

}  // namespace gufo::models::pplx_decider
