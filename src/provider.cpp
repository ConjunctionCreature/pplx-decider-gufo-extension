#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/pplx_decider_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "probe.hpp"
#include "runner.hpp"

void pplx_decider_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_pplx_decider::kProvider_pplx_decider);
  registry.AddDecisionProvider({
      .id = "pplx-decider",
      .probe = &gufo::models::pplx_decider::Probe,
      .resolve = &gufo::models::pplx_decider::Resolve,
      .create = &gufo::models::pplx_decider::CreateRunner,
  });
}
