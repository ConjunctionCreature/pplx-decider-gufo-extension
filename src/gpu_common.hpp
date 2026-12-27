#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gufo::models::pplx_decider {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// Loads 16 contiguous FP16 values as a 32-byte WMMA fragment.
__device__ __forceinline__ v16h LoadHalf16(const _Float16* p) {
  union {
    v16h f;
    uint4 q[2];
  } u;
  u.q[0] = reinterpret_cast<const uint4*>(p)[0];
  u.q[1] = reinterpret_cast<const uint4*>(p)[1];
  return u.f;
}

// Keeps the FP32 rounding before the FP16 one, as Gufo does. The empty asm
// stops the compiler merging this conversion into the step that made value,
// which changes rare halfway values. It emits no instruction; keep it.
__device__ __forceinline__ __half RoundActivation(float value) {
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}

}  // namespace gufo::models::pplx_decider
