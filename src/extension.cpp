#include <gufo/ext/decision.hpp>
#include <gufo/ext/registry.hpp>

#include "probe.hpp"

void pplx_decider_register([[maybe_unused]] gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddDecisionProvider({
      .id = "pplx-decider",
      .probe = &gufo::models::pplx_decider::Probe,
      .resolve = &gufo::models::pplx_decider::Resolve,
      .create = nullptr,
  });
#endif
}
