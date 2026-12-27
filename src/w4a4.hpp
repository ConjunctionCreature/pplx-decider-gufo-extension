#pragma once

#include <cstddef>

namespace gufo::models::pplx_decider {

// Block size of the Walsh-Hadamard rotation and per-block int4 scale.
constexpr std::size_t kW4Block = 1024;

// Input width rounded up to a multiple of kW4Block (zero-padded in W4A4).
constexpr std::size_t W4PaddedK(std::size_t k) {
  return ((k + kW4Block - 1) / kW4Block) * kW4Block;
}

// Applies a normalized kW4Block-point Walsh-Hadamard transform to every
// kW4Block-wide slice of FP16 input x ([batch][k]), zero-padding each row to
// k_pad = W4PaddedK(k) when k is not a multiple of kW4Block, and quantizes
// each slice to signed 4-bit integers [-8, 7] with symmetric scale =
// max(amax, 1e-12) * clip / 7.
// Writes packed two's-complement nibbles to xq ([batch][k_pad / 2]) and FP32
// scales to xs ([batch][k_pad / kW4Block]). k must be positive.
// Kernel launch errors are checked at pass end by the caller (hipGetLastError).
void W4RotateQuantize(const void* x_fp16, void* xq, float* xs,
                      std::size_t batch, std::size_t k, float clip);

// y (FP32, [batch][m]) = rotated per-kW4Block W4A4 matmul of wq/ws
// ([m][k / 2] packed int4, [m][k / kW4Block] FP32) times xq/xs
// ([batch][k / 2] packed int4, [batch][k / kW4Block] FP32).
// With gate != nullptr (FP32, [batch][m]), y is FP16 silu(gate) * result
// (matching HalfMultiply).
// With lora_b != nullptr (BF16, [m][lora_k]) and lora_x (FP16,
// [batch][lora_k]), adds lora_b * lora_x before any gate. Unlike HalfMultiply,
// which sums the adapter apart and adds it at the end (rank a multiple of 64),
// this adds it into the same FP32 sum as the main product (rank a multiple of
// 16). m must be a multiple of 128; k is the padded width W4PaddedK(input
// width), a multiple of kW4Block. Kernel launch errors are checked at pass end
// by the caller (hipGetLastError).
void W4Multiply(const void* wq, const float* ws, const void* xq,
                const float* xs, void* y, std::size_t batch, std::size_t m,
                std::size_t k, const float* gate = nullptr,
                const void* lora_b = nullptr, const void* lora_x = nullptr,
                std::size_t lora_k = 0);

}  // namespace gufo::models::pplx_decider
