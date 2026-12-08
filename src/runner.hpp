#ifndef PPLX_DECIDER_RUNNER_HPP_
#define PPLX_DECIDER_RUNNER_HPP_

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>

namespace gufo::models::pplx_decider {

[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error);

}  // namespace gufo::models::pplx_decider

#endif  // PPLX_DECIDER_RUNNER_HPP_
