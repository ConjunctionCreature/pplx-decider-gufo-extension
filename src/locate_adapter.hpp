#ifndef PPLX_DECIDER_LOCATE_ADAPTER_HPP_
#define PPLX_DECIDER_LOCATE_ADAPTER_HPP_

#include <cstdint>
#include <filesystem>
#include <optional>

#include "engine.hpp"
#include "locate.hpp"

namespace gufo::models::pplx_decider {

// The checkpoint's locate-span folder: the LoRA adapter (loaded into the
// engine), the marker's embedding and the span head.
class LocateAdapter {
public:
  LocateAdapter(Engine& engine, const std::filesystem::path& folder);
  std::uint32_t marker() const { return marker_; }
  const SpanHead& head() const { return *head_; }

private:
  std::uint32_t marker_ = 0;
  std::optional<SpanHead> head_;
};

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_LOCATE_ADAPTER_HPP_
