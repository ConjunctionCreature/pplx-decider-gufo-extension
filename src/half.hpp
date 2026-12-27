#pragma once

#include <cstddef>
#include <gufo/ext/gguf_reader.hpp>

namespace gufo::models::pplx_decider {

// x += add (when not null); out = FP16 RMSNorm(x) * weight.
void HalfAddNorm(float* x, const float* add, const float* weight, void* out,
                 std::size_t batch, std::size_t dim, float eps);
// out (FP16) = x * sigmoid(gate), count values.
void HalfGate(const float* x, const float* gate, void* out, std::size_t count);
// Whether HalfMultiply reads weights stored as type.
bool HalfReads(gufo::core::GgmlType type);
// out (FP16) = RMSNorm(raw) * norm * silu(gate), per head of dim numbers:
// the recurrent layers' output, for an ssm_out weight read by HalfMultiply.
void HalfNormGate(const float* raw, const float* norm, const float* gate,
                  void* out, std::size_t batch, std::size_t heads,
                  std::size_t dim);
// y (FP32) = w (Q8_0 or BF16) times x (FP16), per token. With a gate (FP32,
// [batch][m]), y is FP16 silu(gate) * that product instead: the up projection
// with SwiGLU. With lora_b (BF16, [m][lora_k]), y also gets lora_b times lora_x
// (FP16, [batch][lora_k]): the locate adapter's B, added before any gate.
void HalfMultiply(gufo::core::GgmlType type, const void* w, const void* x,
                  void* y, std::size_t batch, std::size_t m, std::size_t k,
                  const float* gate = nullptr, const void* lora_b = nullptr,
                  const void* lora_x = nullptr, std::size_t lora_k = 0);
// y (FP16) = silu(gate_w times x) * (up_w times x), both m rows: the
// feedforward's gate and up in one pass, same numbers as HalfMultiply's
// FP32 gate then its SwiGLU up. No adapter.
void HalfMultiplyPair(gufo::core::GgmlType type, const void* gate_w,
                      const void* up_w, const void* x, void* y,
                      std::size_t batch, std::size_t m, std::size_t k);
// One part of HalfMultiplyGroup: y (FP32) = w times x, m rows.
struct HalfPart {
  const void* w;
  float* y;
  std::size_t m;
};
// Up to kHalfParts multiplies of the same x and weight type in one launch,
// same numbers as one HalfMultiply each. No adapter. The parts must all be
// over 64 rows, or all 64 or fewer, so each keeps its own tile size.
constexpr std::size_t kHalfParts = 3;
void HalfMultiplyGroup(gufo::core::GgmlType type, const HalfPart* parts,
                       std::size_t count, const void* x, std::size_t batch,
                       std::size_t k);
// out (FP16) = x, count values.
void HalfRound(const float* x, void* out, std::size_t count);

}  // namespace gufo::models::pplx_decider
