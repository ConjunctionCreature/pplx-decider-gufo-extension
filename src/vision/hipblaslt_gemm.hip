// Copied from Gufo f81a286 (MIT, Copyright (c) 2026 gufo contributors), file
// src/families/qwen/kernels/hipblaslt_gemm.hip. Only Flash uses this copy; the
// 27B keeps Gufo's own. Changes: namespace, public <gufo/ext/...> includes; the
// unused plan tuning and saving (TuneBf16, SavePlans) and the
// GUFO_HIPBLASLT_PLAN_CACHE environment variable are removed.
#if defined(ENGINE_ENABLE_HIP)
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/dispatch_telemetry.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/hipblaslt_plan_database.hpp>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "gemm.hpp"

namespace gufo::models::pplx_decider::vision_copy {
using namespace ::gufo::hip;  // detail:: and the HIP helpers stay Gufo's

namespace {

constexpr std::size_t kHipblasLtMaxAlgorithms = 16;
constexpr std::size_t kHipblasLtWideFfnThreshold = 3;
constexpr std::size_t kHipblasLtLargeBatch = 256;
constexpr std::size_t kHipblasLtLargeWideRank = 4;
constexpr std::size_t kHipblasLtTallRank = 5;
constexpr std::size_t kMaxPersistedWorkspaceBytes = 256ULL * 1024 * 1024;

struct HipblasLtPlan {
  std::size_t batch_size{0};
  std::size_t m{0};
  std::size_t k{0};
  hipblasLtMatmulDesc_t operation{nullptr};
  hipblasLtMatrixLayout_t a_layout{nullptr};
  hipblasLtMatrixLayout_t x_layout{nullptr};
  hipblasLtMatrixLayout_t y_layout{nullptr};
  hipblasLtMatmulAlgo_t algorithm{};
  std::size_t workspace_bytes{0};
  std::uint64_t median_nanoseconds{0};
  std::string solution_name;
  std::string kernel_name;
  std::string source{"heuristic"};
  std::string persistent_cache_status{"disabled"};
  double resolution_us{0.0};

  HipblasLtPlan() = default;
  HipblasLtPlan(const HipblasLtPlan&) = delete;
  HipblasLtPlan& operator=(const HipblasLtPlan&) = delete;

  ~HipblasLtPlan() {
    if (a_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(a_layout);
    }
    if (x_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(x_layout);
    }
    if (y_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(y_layout);
    }
    if (operation != nullptr) {
      (void)hipblasLtMatmulDescDestroy(operation);
    }
  }
};

[[nodiscard]] std::size_t SelectHipblasLtHeuristicRank(
    std::size_t batch_size, std::size_t m, std::size_t k,
    std::size_t result_count) noexcept {
  if (batch_size >= kHipblasLtLargeBatch) {
    if (m <= 1024) {
      return kHipblasLtLargeWideRank;
    }
    return k >= kHipblasLtWideFfnThreshold * m ? kHipblasLtTallRank
                                               : kHipblasLtLargeWideRank;
  }
  const std::size_t tall_m_threshold = batch_size >= 128 ? k : 2 * k;
  if (m > tall_m_threshold || k >= kHipblasLtWideFfnThreshold * m) {
    return kHipblasLtTallRank;
  }
  return result_count - 1;
}

[[nodiscard]] bool IsUsable(const hipblasLtMatmulHeuristicResult_t& result,
                            std::size_t workspace_capacity) noexcept {
  return result.state == HIPBLAS_STATUS_SUCCESS &&
         result.workspaceSize <= workspace_capacity;
}

[[nodiscard]] std::unique_ptr<HipblasLtPlan> CreateHipblasLtDescriptorPlan(
    std::size_t batch_size, std::size_t m, std::size_t k) {
  auto plan = std::make_unique<HipblasLtPlan>();
  plan->batch_size = batch_size;
  plan->m = m;
  plan->k = k;

  if (hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  if (hipblasLtMatmulDescSetAttribute(
          plan->operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
          sizeof(transpose)) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  if (hipblasLtMatrixLayoutCreate(&plan->a_layout, HIP_R_16BF, k, m, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&plan->x_layout, HIP_R_16BF, k, batch_size,
                                  k) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&plan->y_layout, HIP_R_32F, m, batch_size,
                                  m) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  return plan;
}

[[nodiscard]] detail::HipblasLtPlanDatabaseKey CurrentPlanDatabaseKey(
    hipblasLtHandle_t handle) {
  hipDeviceProp_t properties{};
  int device = 0;
  int hip_runtime_version = 0;
  int hipblaslt_version = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipGetDeviceProperties(&properties, device) != hipSuccess ||
      hipRuntimeGetVersion(&hip_runtime_version) != hipSuccess ||
      hipblasLtGetVersion(handle, &hipblaslt_version) !=
          HIPBLAS_STATUS_SUCCESS) {
    return {};
  }

  std::ostringstream fingerprint;
  fingerprint << properties.gcnArchName << '|' << properties.name
              << "|cu=" << properties.multiProcessorCount
              << "|wave=" << properties.warpSize
              << "|asic=" << properties.asicRevision;
  return {
      .hardware_fingerprint = fingerprint.str(),
      .hip_runtime_version = static_cast<std::uint32_t>(hip_runtime_version),
      .hipblaslt_version = static_cast<std::uint32_t>(hipblaslt_version),
  };
}

[[nodiscard]] std::string DatabaseLoadStatusName(
    detail::HipblasLtPlanDatabaseLoadStatus status) {
  switch (status) {
    case detail::HipblasLtPlanDatabaseLoadStatus::kLoaded:
      return "loaded";
    case detail::HipblasLtPlanDatabaseLoadStatus::kNotFound:
      return "not_found";
    case detail::HipblasLtPlanDatabaseLoadStatus::kInvalid:
      return "invalid";
    case detail::HipblasLtPlanDatabaseLoadStatus::kIncompatible:
      return "incompatible";
  }
  return "invalid";
}

[[nodiscard]] bool RestorePersistedAlgorithm(
    hipblasLtHandle_t handle, HipblasLtPlan& plan,
    const detail::HipblasLtPlanRecord& record, std::size_t workspace_capacity,
    bool* solution_library_ready) {
  static_assert(std::is_trivially_copyable_v<hipblasLtMatmulAlgo_t>);
  if (record.algorithm_blob.size() != sizeof(hipblasLtMatmulAlgo_t)) {
    plan.persistent_cache_status = "invalid_descriptor";
    return false;
  }

  // hipblasLtMatmulAlgo_t is trivially copyable but not process-stable: its
  // opaque bytes can contain solution-library state established by the
  // process that wrote the database. Replaying one raw descriptor happened to
  // work after the first library lookup, but a database containing a second
  // algorithm ID could segfault during prewarm. Reconstruct every descriptor
  // from the stable solution index, then validate it below.
  std::vector<int> indices{record.algorithm_id};
  std::vector<hipblasLtMatmulHeuristicResult_t> results;
  if (hipblaslt_ext::getAlgosFromIndex(handle, indices, results) !=
          HIPBLAS_STATUS_SUCCESS ||
      results.empty()) {
    plan.persistent_cache_status = "algorithm_unavailable";
    return false;
  }
  hipblasLtMatmulAlgo_t algorithm = results.front().algo;
  *solution_library_ready = true;
  if (hipblaslt_ext::getIndexFromAlgo(algorithm) != record.algorithm_id) {
    plan.persistent_cache_status = "algorithm_changed";
    return false;
  }
  constexpr float alpha = 1.0F;
  constexpr float beta = 0.0F;
  std::size_t workspace_bytes = 0;
  if (hipblaslt_ext::matmulIsAlgoSupported(
          handle, plan.operation, &alpha, plan.a_layout, plan.x_layout, &beta,
          plan.y_layout, plan.y_layout, algorithm,
          workspace_bytes) != HIPBLAS_STATUS_SUCCESS) {
    plan.persistent_cache_status = "unsupported";
    return false;
  }
  if (workspace_bytes > workspace_capacity ||
      workspace_bytes != record.workspace_bytes) {
    plan.persistent_cache_status = "workspace_mismatch";
    return false;
  }

  const std::string solution_name =
      hipblaslt_ext::getSolutionNameFromAlgo(handle, algorithm);
  const std::string kernel_name =
      hipblaslt_ext::getKernelNameFromAlgo(handle, algorithm);
  if ((!record.solution_name.empty() &&
       solution_name != record.solution_name) ||
      (!record.kernel_name.empty() && kernel_name != record.kernel_name)) {
    plan.persistent_cache_status = "algorithm_changed";
    return false;
  }

  plan.algorithm = algorithm;
  plan.workspace_bytes = workspace_bytes;
  plan.median_nanoseconds = record.median_nanoseconds;
  plan.solution_name = solution_name;
  plan.kernel_name = kernel_name;
  plan.source = "persistent";
  plan.persistent_cache_status = "hit";
  return true;
}

[[nodiscard]] bool SelectHeuristicAlgorithm(hipblasLtHandle_t handle,
                                            HipblasLtPlan& plan,
                                            std::size_t workspace_capacity) {
  hipblasLtMatmulPreference_t preference = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&preference) != HIPBLAS_STATUS_SUCCESS) {
    return false;
  }
  const auto preference_status = hipblasLtMatmulPreferenceSetAttribute(
      preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &workspace_capacity, sizeof(workspace_capacity));

  std::vector<hipblasLtMatmulHeuristicResult_t> results(
      kHipblasLtMaxAlgorithms);
  int result_count = 0;
  const auto heuristic_status =
      preference_status == HIPBLAS_STATUS_SUCCESS
          ? hipblasLtMatmulAlgoGetHeuristic(
                handle, plan.operation, plan.a_layout, plan.x_layout,
                plan.y_layout, plan.y_layout, preference,
                static_cast<int>(results.size()), results.data(), &result_count)
          : preference_status;
  (void)hipblasLtMatmulPreferenceDestroy(preference);

  if (heuristic_status != HIPBLAS_STATUS_SUCCESS || result_count <= 0) {
    return false;
  }

  const auto result_span =
      std::span(results.data(), static_cast<std::size_t>(result_count));
  const auto preferred_rank = SelectHipblasLtHeuristicRank(
      plan.batch_size, plan.m, plan.k, result_span.size());
  if (preferred_rank < result_span.size() &&
      IsUsable(result_span[preferred_rank], workspace_capacity)) {
    plan.algorithm = result_span[preferred_rank].algo;
    plan.workspace_bytes = result_span[preferred_rank].workspaceSize;
    return true;
  }

  const auto fallback = std::ranges::find_if(
      result_span,
      [&](const auto& result) { return IsUsable(result, workspace_capacity); });
  if (fallback == result_span.end()) {
    return false;
  }
  plan.algorithm = fallback->algo;
  plan.workspace_bytes = fallback->workspaceSize;
  return true;
}

[[nodiscard]] std::unique_ptr<HipblasLtPlan> CreateHipblasLtPlan(
    hipblasLtHandle_t handle, std::size_t batch_size, std::size_t m,
    std::size_t k, const detail::HipblasLtPlanDatabase* database,
    std::string_view database_status, std::size_t workspace_capacity,
    bool* solution_library_ready) {
  const auto start = std::chrono::steady_clock::now();
  auto plan = CreateHipblasLtDescriptorPlan(batch_size, m, k);
  if (plan == nullptr) {
    return nullptr;
  }
  plan->persistent_cache_status = std::string(database_status);

  if (database != nullptr) {
    const auto* record = detail::FindHipblasLtPlanRecord(
        *database, batch_size, m, k, detail::HipblasLtPlanDataType::kBfloat16);
    if (record != nullptr &&
        RestorePersistedAlgorithm(handle, *plan, *record, workspace_capacity,
                                  solution_library_ready)) {
      plan->resolution_us = std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - start)
                                .count();
      return plan;
    }
    if (record == nullptr) {
      plan->persistent_cache_status = "miss";
    }
  }

  if (!SelectHeuristicAlgorithm(handle, *plan, workspace_capacity)) {
    return nullptr;
  }
  *solution_library_ready = true;
  plan->solution_name =
      hipblaslt_ext::getSolutionNameFromAlgo(handle, plan->algorithm);
  plan->kernel_name =
      hipblaslt_ext::getKernelNameFromAlgo(handle, plan->algorithm);
  plan->resolution_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - start)
                            .count();
  return plan;
}

}  // namespace

struct HipblasLtGemm::Impl {
  struct PlanLookup {
    HipblasLtPlan* plan{nullptr};
    bool cache_hit{false};
  };

  hipblasLtHandle_t handle{nullptr};
  void* workspace{nullptr};
  std::size_t workspace_capacity{0};
  detail::HipblasLtPlanDatabaseKey database_key;
  detail::HipblasLtPlanDatabase database;
  bool database_loaded{false};
  bool solution_library_ready{false};
  std::string database_status{"disabled"};
  std::vector<std::unique_ptr<HipblasLtPlan>> plans;

  explicit Impl(const HipblasLtGemmOptions& options) {
    if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      return;
    }
    database_key = CurrentPlanDatabaseKey(handle);

    const std::string& database_path = options.plan_database_path;
    std::size_t requested_workspace = options.tuning_workspace_bytes;
    if (!database_path.empty() && !database_key.hardware_fingerprint.empty()) {
      auto loaded =
          detail::LoadHipblasLtPlanDatabase(database_path, database_key);
      database_status = DatabaseLoadStatusName(loaded.status);
      if (loaded.status == detail::HipblasLtPlanDatabaseLoadStatus::kLoaded) {
        database = std::move(loaded.database);
        database_loaded = true;
        for (const auto& record : database.records) {
          requested_workspace = std::max<std::size_t>(requested_workspace,
                                                      record.workspace_bytes);
        }
      }
    }
    requested_workspace =
        std::min(requested_workspace, kMaxPersistedWorkspaceBytes);
    if (requested_workspace > 0 &&
        hipMalloc(&workspace, requested_workspace) == hipSuccess) {
      workspace_capacity = requested_workspace;
    }
  }

  ~Impl() {
    plans.clear();
    if (workspace != nullptr) {
      (void)hipFree(workspace);
    }
    if (handle != nullptr) {
      (void)hipblasLtDestroy(handle);
    }
  }

  [[nodiscard]] PlanLookup GetPlan(std::size_t batch_size, std::size_t m,
                                   std::size_t k) {
    const auto existing = std::ranges::find_if(plans, [&](const auto& plan) {
      return plan->batch_size == batch_size && plan->m == m && plan->k == k;
    });
    if (existing != plans.end()) {
      return {.plan = existing->get(), .cache_hit = true};
    }
    auto plan = CreateHipblasLtPlan(
        handle, batch_size, m, k, database_loaded ? &database : nullptr,
        database_status, workspace_capacity, &solution_library_ready);
    if (plan == nullptr) {
      return {};
    }
    auto* result = plan.get();
    plans.push_back(std::move(plan));
    return {.plan = result, .cache_hit = false};
  }
};

HipblasLtGemm::HipblasLtGemm(HipblasLtGemmOptions options)
    : impl_(std::make_unique<Impl>(options)) {}

HipblasLtGemm::~HipblasLtGemm() = default;

HipblasLtGemm::HipblasLtGemm(HipblasLtGemm&&) noexcept = default;

HipblasLtGemm& HipblasLtGemm::operator=(HipblasLtGemm&&) noexcept = default;

bool HipblasLtGemm::RunBf16(const void* a_bf16, const void* x_bf16, float* y,
                            std::size_t batch_size, std::size_t m,
                            std::size_t k, hipStream_t stream,
                            HipblasLtDispatchInfo* dispatch_info) {
  if (impl_ == nullptr || impl_->handle == nullptr || batch_size == 0 ||
      m == 0 || k == 0) {
    return false;
  }
  const auto lookup = impl_->GetPlan(batch_size, m, k);
  if (lookup.plan == nullptr) {
    return false;
  }

  const float alpha = 1.0F;
  const float beta = 0.0F;
  const bool succeeded =
      hipblasLtMatmul(impl_->handle, lookup.plan->operation, &alpha, a_bf16,
                      lookup.plan->a_layout, x_bf16, lookup.plan->x_layout,
                      &beta, y, lookup.plan->y_layout, y, lookup.plan->y_layout,
                      &lookup.plan->algorithm, impl_->workspace,
                      lookup.plan->workspace_bytes,
                      stream) == HIPBLAS_STATUS_SUCCESS;
  if (!succeeded) {
    return false;
  }

  if (dispatch_info != nullptr || detail::DispatchTelemetryEnabled()) {
    const int algorithm_id =
        hipblaslt_ext::getIndexFromAlgo(lookup.plan->algorithm);
    if (dispatch_info != nullptr) {
      *dispatch_info = {
          .algorithm_id = algorithm_id,
          .solution_name = lookup.plan->solution_name,
          .kernel_name = lookup.plan->kernel_name,
          .plan_source = lookup.plan->source,
          .persistent_cache_status = lookup.plan->persistent_cache_status,
          .workspace_bytes = lookup.plan->workspace_bytes,
          .plan_resolution_us = lookup.plan->resolution_us,
          .plan_cache_hit = lookup.cache_hit,
      };
    }
    detail::EmitHipblasLtDispatch(
        batch_size, m, k, algorithm_id, lookup.plan->solution_name,
        lookup.plan->kernel_name, lookup.plan->source,
        lookup.plan->persistent_cache_status, lookup.plan->workspace_bytes,
        lookup.cache_hit);
  }
  return true;
}

}  // namespace gufo::models::pplx_decider::vision_copy
#endif  // defined(ENGINE_ENABLE_HIP)
