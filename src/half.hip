// 16-bit multiplies. Copied from Gufo's internal (not extension API)
// src/families/qwen/kernels/prefill_fp16.hip at f81a286 (MIT, Copyright (c)
// 2026 gufo contributors) and cut down to what this model uses: Q8_0 and BF16
// weights and the 256x256 tile Gufo picks for them. The Q8_0 block layout comes
// from src/families/qwen/hip_common/quant_ops.hpp at the same revision; Gufo
// derives it from ggml-org/llama.cpp (MIT). Weights are scaled in FP32, rounded
// to FP16, multiplied by FP16 inputs and summed in FP32.
// RowBytes and the 16-byte loads are rewritten, not copied.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "gpu_common.hpp"
#include "half.hpp"

namespace gufo::models::pplx_decider {
namespace {

using gufo::core::GgmlType;

// GGUF Q8_0 weight block, as llama.cpp stores it.
struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34);

// Bytes in one weight row of k numbers.
std::size_t RowBytes(GgmlType type, std::size_t k) {
  if (type == GgmlType::kQ8_0)
    return (k / 32) * sizeof(Q8_0Block);
  if (type == GgmlType::kBF16)
    return k * 2;
  return 0;
}

// One 16-number piece of a weight row as stored: raw bytes and (for Q8_0) its
// scale. Fetched early, unpacked just before use.
template<GgmlType Type>
struct RawWeights {
  static_assert(Type == GgmlType::kQ8_0 || Type == GgmlType::kBF16);
  std::uint32_t low[4];
  std::uint32_t high[Type == GgmlType::kBF16 ? 4 : 1];
  __half d;
};

// Loads the sub-th 16-number piece of the row starting at row.
template<GgmlType Type>
__device__ __forceinline__ RawWeights<Type> LoadRaw(const void* row,
                                                    unsigned sub) {
  RawWeights<Type> r{};
  if constexpr (Type == GgmlType::kBF16) {
    const auto* p = static_cast<const std::uint8_t*>(row) + (sub * 32);
    __builtin_memcpy(r.low, p, 16);
    __builtin_memcpy(r.high, p + 16, 16);
  } else {
    const auto& b = static_cast<const Q8_0Block*>(row)[sub / 2];
    r.d = b.d;
    __builtin_memcpy(r.low, b.qs + ((sub % 2) * 16), 16);
  }
  return r;
}

// Permute 16-byte halves and the shared-memory row to avoid bank conflicts.
__device__ __forceinline__ v16h LoadSwizzled(const short* p) {
  union {
    v16h f;
    uint4 q[2];
  } bits;
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  bits.q[0] = reinterpret_cast<const uint4*>(p)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1];
  return bits.f;
}
__device__ __forceinline__ void StoreSwizzled(short* p, uint4 lo, uint4 hi,
                                              unsigned row) {
  const unsigned shift = (row ^ (row >> 2)) & 1;
  reinterpret_cast<uint4*>(p)[shift] = lo;
  reinterpret_cast<uint4*>(p)[shift ^ 1] = hi;
}

// y[token][row] = sum over k of w[row][k] * x[token][k]. With SwiGLU, y is
// FP16 silu(gate) * that sum instead. k must be a multiple of 64.
// Tiles of BM rows x BM tokens, BM * 4 threads. Every output gets the same
// steps over k whatever the tile, so all tile sizes give identical answers.
// With lora_b (BF16, [m][lora_k]), y also gets lora_b times lora_x (FP16,
// [batch][lora_k]): the locate adapter's B, summed apart and added at the
// end, as a second multiply adding into y would.
// Pair: w is the gate weight and w2 the up weight, m rows each. Row tiles
// alternate gate, up, so each wave holds both for the same 16 rows and writes
// y = FP16 silu(gate) * up, the SwiGLU HalfGemm's answer without the FP32 gate.
// Group: w, y and m come from `parts`, by row tile: up to kHalfParts weights
// multiplied by the same x in one launch, each as its own HalfGemm would.
struct Parts {
  const void* w[kHalfParts];
  float* y[kHalfParts];
  int m[kHalfParts];
  int end[kHalfParts];  // one past each part's last row tile
};
template<GgmlType Type, bool SwiGLU, int BM = 256, bool Lora = false,
         bool Pair = false, bool Group = false>
__launch_bounds__(BM * 4) __global__
    void HalfGemm(const void* __restrict__ w, const short* __restrict__ x,
                  float* __restrict__ y, int batch, int m, int k,
                  const float* __restrict__ gate, std::size_t row_bytes,
                  const void* __restrict__ lora_b,
                  const short* __restrict__ lora_x, int lora_k,
                  const void* __restrict__ w2 = nullptr, Parts parts = {}) {
  // 256 rows x 256 tokens per block, 8 x 4 waves, 4 steps of 16 per load;
  // 128 x 128, 4 x 4 waves, for short prompts; or 64 x 64, 4 x 2 waves, for
  // weights with few rows.
  constexpr int BN = BM, BK = 4, WN = BM >= 128 ? 4 : 2;
  constexpr int RW = BM * BK / 32 / WN;  // waves along the rows
  constexpr int WRS = BM / 16 / RW, WTS = BN / 16 / WN;
  static_assert(!Pair || (WRS == 2 && !SwiGLU && !Lora));
  static_assert(!Group || (!Pair && !SwiGLU && !Lora));
  __shared__ short s_a[BK][BM / 16][16][16];
  __shared__ short s_b[BK][BN / 16][16][16];

  const int tid = static_cast<int>(threadIdx.x), wave = tid / 32,
            lane = tid % 32, sl = lane & 15, wr = wave / WN, wt = wave % WN;

  // Groups of 8 row tiles walk the tokens together, so inputs are reused.
  const unsigned first = (blockIdx.y >> 3) << 3,
                 within = (blockIdx.y & 7) * gridDim.x + blockIdx.x,
                 rows = min(8U, gridDim.y - first);
  int r_block = static_cast<int>(first + within % rows) * BM;
  const int t_block = static_cast<int>(within / rows) * BN;
  if constexpr (Group) {
    const int tile = r_block / BM;
    int p = 0;
    while (p + 1 < static_cast<int>(kHalfParts) && tile >= parts.end[p])
      ++p;
    r_block = (tile - (p ? parts.end[p - 1] : 0)) * BM;
    w = parts.w[p];
    y = parts.y[p];
    m = parts.m[p];
  }

  // Each thread loads one 16-wide piece of one weight row and one token.
  // Rows and tokens past the end read the last one; the store skips them.
  const int row = tid / BK, ks = tid % BK, placed = row ^ ks;
  const int w_index =
      Pair ? (r_block / 2) + (row / 32 * 16) + (row % 16) : r_block + row;
  const auto* w_row =
      static_cast<const std::uint8_t*>(Pair && (row / 16 % 2) ? w2 : w) +
      static_cast<std::size_t>(min(w_index, m - 1)) * row_bytes;
  const short* x_row =
      x + static_cast<std::size_t>(min(t_block + row, batch - 1)) * k;

  // Adds weights times inputs, length long, to sums, 16 at a time in order.
  const auto accumulate = [&]<GgmlType T>(const std::uint8_t* weights,
                                          const short* inputs, int length,
                                          v8f(&sums)[WRS][WTS]) {
    RawWeights<T> raw;
    uint4 input[2];
    const auto fetch = [&](int ks0) {
      const int kk = ks0 + ks;
      raw = LoadRaw<T>(weights, kk);
      const short* src = inputs + static_cast<std::size_t>(kk) * 16;
      input[0] = *reinterpret_cast<const uint4*>(src);
      input[1] = *reinterpret_cast<const uint4*>(src + 8);
    };
    const auto commit = [&]() {
      union {
        v16h f;
        uint4 u[2];
      } packed;
      if constexpr (T == GgmlType::kBF16) {
        // BF16 is the top half of an FP32, so widening is exact; FP16 then
        // rounds only weights below about 6e-5.
        union {
          std::uint32_t w[8];
          std::uint16_t h[16];
        } bits;
        __builtin_memcpy(bits.w, raw.low, 16);
        __builtin_memcpy(bits.w + 4, raw.high, 16);
#pragma unroll
        for (int j = 0; j < 16; ++j)
          packed.f[j] = static_cast<_Float16>(
              __uint_as_float(static_cast<std::uint32_t>(bits.h[j]) << 16));
      } else {
        std::int8_t q[16];
        __builtin_memcpy(q, raw.low, 16);
        const float scale = __half2float(raw.d);
#pragma unroll
        for (int j = 0; j < 16; ++j)
          packed.f[j] =
              static_cast<_Float16>(__fmul_rn(scale, static_cast<float>(q[j])));
      }
      StoreSwizzled(&s_a[ks][placed / 16][placed % 16][0], packed.u[0],
                    packed.u[1], row);
      StoreSwizzled(&s_b[ks][placed / 16][placed % 16][0], input[0], input[1],
                    row);
    };

    const int ksteps = length / 16;
    fetch(0);
    for (int ks0 = 0; ks0 < ksteps; ks0 += BK) {
      commit();
      __syncthreads();
      if (ks0 + BK < ksteps)
        fetch(ks0 + BK);
#pragma unroll
      for (int s = 0; s < BK; ++s) {
        // A struct per fragment keeps clang from merging them into one vector.
        struct Fragment {
          v16h v;
        } a[WRS];
#pragma unroll
        for (int i = 0; i < WRS; ++i)
          a[i].v = LoadSwizzled(&s_a[s][(wr * WRS) + i][sl ^ s][0]);
#pragma unroll
        for (int j = 0; j < WTS; ++j) {
          const v16h b = LoadSwizzled(&s_b[s][(wt * WTS) + j][sl ^ s][0]);
#pragma unroll
          for (int i = 0; i < WRS; ++i)
            sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, a[i].v,
                                                                    sums[i][j]);
        }
      }
      __syncthreads();
    }
  };
  v8f acc[WRS][WTS] = {};
  accumulate.template operator()<Type>(w_row, x_row, k, acc);
  if constexpr (Lora) {
    v8f extra[WRS][WTS] = {};
    accumulate.template operator()<GgmlType::kBF16>(
        static_cast<const std::uint8_t*>(lora_b) +
            static_cast<std::size_t>(min(r_block + row, m - 1)) * lora_k * 2,
        lora_x +
            static_cast<std::size_t>(min(t_block + row, batch - 1)) * lora_k,
        lora_k, extra);
#pragma unroll
    for (int i = 0; i < WRS; ++i)
#pragma unroll
      for (int j = 0; j < WTS; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l)
          acc[i][j][l] = __fadd_rn(acc[i][j][l], extra[i][j][l]);
  }

  const int hi = lane / 16;
  if constexpr (Pair) {
    const int r = (r_block / 2) + (wr * 16) + sl;
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int t0 = t_block + ((wt * WTS + j) * 16);
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int token = t0 + 2 * l + hi;
        if (r >= m || token >= batch)
          continue;
        const float g = acc[0][j][l];
        const float sig = 1.0F / (1.0F + expf(-g));
        reinterpret_cast<__half*>(y)[std::size_t(token) * m + r] =
            RoundActivation(__fmul_rn(g * sig, acc[1][j][l]));
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < WRS; ++i) {
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int r = r_block + ((wr * WRS + i) * 16) + sl;
      const int t0 = t_block + ((wt * WTS + j) * 16);
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int token = t0 + 2 * l + hi;
        if (r >= m || token >= batch)
          continue;
        const std::size_t at = std::size_t(token) * m + r;
        if constexpr (SwiGLU) {
          const float g = gate[at];
          const float sig = 1.0F / (1.0F + expf(-g));
          reinterpret_cast<__half*>(y)[at] =
              RoundActivation(__fmul_rn(g * sig, acc[i][j][l]));
        } else {
          y[at] = acc[i][j][l];
        }
      }
    }
  }
}

// x += add (when given), then out = FP16 of RMS-normalised x times weight.
// Each thread keeps its values in registers, so x and add are read once.
constexpr std::size_t kNormPerThread = 20;  // 5120 wide, 256 threads
__global__ void HalfNorm(float* x, const float* add, const float* weight,
                         __half* out, std::size_t dim, float eps) {
  const std::size_t base = blockIdx.x * dim, tid = threadIdx.x;
  float v[kNormPerThread];
  float sum_sq = 0;
#pragma unroll
  for (std::size_t k = 0; k < kNormPerThread; ++k) {
    const std::size_t i = tid + (k * 256);
    if (i < dim) {
      v[k] = add ? __fadd_rn(x[base + i], add[base + i]) : x[base + i];
      sum_sq += v[k] * v[k];
    }
  }
  __shared__ float sums[256];
  sums[tid] = sum_sq;
  __syncthreads();
  for (unsigned stride = 128; stride; stride /= 2) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(dim) + eps);
#pragma unroll
  for (std::size_t k = 0; k < kNormPerThread; ++k) {
    const std::size_t i = tid + (k * 256);
    if (i < dim) {
      if (add)
        x[base + i] = v[k];
      out[base + i] = RoundActivation(__fmul_rn(v[k] * inv, weight[i]));
    }
  }
}

// out = FP16 of x * sigmoid(gate): the attention output gate.
__global__ void Gate(const float* x, const float* gate, __half* out,
                     std::size_t count) {
  const std::size_t i = (blockIdx.x * std::size_t{256}) + threadIdx.x;
  if (i < count)
    out[i] = RoundActivation(x[i] * (1.0F / (1.0F + expf(-gate[i]))));
}

// Recurrent output, one block per head and token: out = FP16 of
// RMS-normalised raw times norm times silu(gate). Same steps and summing
// order as Gufo's LaunchBatchedFusedSSMPostNormGateQuantizeQ8_1 (in
// prefill_quant_gemm.hip at f81a286), which writes 8-bit instead.
__global__ void NormGate(const float* raw, const float* norm, const float* gate,
                         __half* out, std::size_t width, unsigned dim) {
  const std::size_t at = blockIdx.y * width + blockIdx.x * dim + threadIdx.x;
  const unsigned tid = threadIdx.x;
  const float v = tid < dim ? raw[at] : 0.0F;
  float sq = v * v;
  for (int offset = 16; offset > 0; offset >>= 1)
    sq += __shfl_xor(sq, offset);
  __shared__ float wave_sums[4];
  if (tid % 32 == 0)
    wave_sums[tid / 32] = sq;
  __syncthreads();
  if (tid >= dim)
    return;
  const float total = wave_sums[0] + wave_sums[1] + wave_sums[2] + wave_sums[3];
  const float g = gate[at];
  const float sig = 1.0F / (1.0F + expf(-g));
  out[at] =
      RoundActivation(v * rsqrtf(total / static_cast<float>(dim) + 1e-6F) *
                      norm[tid] * (g * sig));
}

}  // namespace

void HalfNormGate(const float* raw, const float* norm, const float* gate,
                  void* out, std::size_t batch, std::size_t heads,
                  std::size_t dim) {
  if (dim != 128)
    throw std::invalid_argument("HalfNormGate: heads must be 128 wide");
  NormGate<<<dim3(heads, batch), 128>>>(raw, norm, gate,
                                        static_cast<__half*>(out), heads * dim,
                                        static_cast<unsigned>(dim));
}

void HalfAddNorm(float* x, const float* add, const float* weight, void* out,
                 std::size_t batch, std::size_t dim, float eps) {
  if (dim > kNormPerThread * 256)
    throw std::invalid_argument("HalfAddNorm: wider than 5120");
  HalfNorm<<<batch, 256>>>(x, add, weight, static_cast<__half*>(out), dim, eps);
}

void HalfGate(const float* x, const float* gate, void* out, std::size_t count) {
  Gate<<<(count + 255) / 256, 256>>>(x, gate, static_cast<__half*>(out), count);
}

namespace {

template<GgmlType Type>
void Launch(const void* w, const void* x, void* y, std::size_t batch,
            std::size_t m, std::size_t k, const float* gate, const void* lora_b,
            const void* lora_x, std::size_t lora_k) {
  const auto* in = static_cast<const short*>(x);
  const auto* adapter_x = static_cast<const short*>(lora_x);
  auto* out = static_cast<float*>(y);
  const int b = static_cast<int>(batch), rows = static_cast<int>(m),
            cols = static_cast<int>(k), rank = static_cast<int>(lora_k);
  const std::size_t row_bytes = RowBytes(Type, k);
  const auto run = [&]<bool SwiGLU, int BM, bool Lora>() {
    const dim3 grid((batch + BM - 1) / BM, (m + BM - 1) / BM);
    HalfGemm<Type, SwiGLU, BM, Lora><<<grid, BM * 4>>>(
        w, in, out, b, rows, cols, gate, row_bytes, lora_b, adapter_x, rank);
  };
  // 64 rows or fewer (the locate adapter's A, the recurrent alpha and beta)
  // use 64-row tiles: a 256-row tile would be mostly empty and leave the GPU
  // idle. So do 128 tokens or fewer, with 128-wide tiles.
  const auto by_size = [&]<bool SwiGLU, bool Lora>() {
    if (m <= 64)
      run.template operator()<SwiGLU, 64, Lora>();
    else if (batch <= 128)
      run.template operator()<SwiGLU, 128, Lora>();
    else
      run.template operator()<SwiGLU, 256, Lora>();
  };
  if (gate)
    lora_b ? by_size.template operator()<true, true>()
           : by_size.template operator()<true, false>();
  else
    lora_b ? by_size.template operator()<false, true>()
           : by_size.template operator()<false, false>();
}

}  // namespace

bool HalfReads(GgmlType type) {
  return type == GgmlType::kQ8_0 || type == GgmlType::kBF16;
}

void HalfMultiplyPair(GgmlType type, const void* gate_w, const void* up_w,
                      const void* x, void* y, std::size_t batch, std::size_t m,
                      std::size_t k) {
  if (!HalfReads(type) || k % 64 != 0)
    throw std::invalid_argument("paired 16-bit multiply: bad weights");
  const auto run = [&]<GgmlType T, int BM>() {
    const dim3 grid((batch + BM - 1) / BM, (2 * m + BM - 1) / BM);
    HalfGemm<T, false, BM, false, true><<<grid, BM * 4>>>(
        gate_w, static_cast<const short*>(x), static_cast<float*>(y),
        static_cast<int>(batch), static_cast<int>(m), static_cast<int>(k),
        nullptr, RowBytes(T, k), nullptr, nullptr, 0, up_w);
  };
  const auto by_size = [&]<GgmlType T>() {
    batch <= 128 ? run.template operator()<T, 128>()
                 : run.template operator()<T, 256>();
  };
  type == GgmlType::kQ8_0 ? by_size.template operator()<GgmlType::kQ8_0>()
                          : by_size.template operator()<GgmlType::kBF16>();
}

void HalfMultiplyGroup(GgmlType type, const HalfPart* parts, std::size_t count,
                       const void* x, std::size_t batch, std::size_t k) {
  if (!HalfReads(type) || k % 64 != 0 || count == 0 || count > kHalfParts)
    throw std::invalid_argument("grouped 16-bit multiply: bad weights");
  const bool small = parts[0].m <= 64;
  for (std::size_t i = 0; i < count; ++i)
    if ((parts[i].m <= 64) != small || parts[i].m == 0)
      throw std::invalid_argument(
          "grouped 16-bit multiply: parts must all be over 64 rows or all "
          "64 or fewer");
  const auto run = [&]<GgmlType T, int BM>() {
    Parts p{};
    int tiles = 0;
    for (std::size_t i = 0; i < kHalfParts; ++i) {
      const HalfPart& part = parts[std::min(i, count - 1)];
      if (i < count)
        tiles += static_cast<int>((part.m + BM - 1) / BM);
      p.w[i] = part.w;
      p.y[i] = part.y;
      p.m[i] = static_cast<int>(part.m);
      p.end[i] = tiles;
    }
    const dim3 grid((batch + BM - 1) / BM, static_cast<unsigned>(tiles));
    HalfGemm<T, false, BM, false, false, true><<<grid, BM * 4>>>(
        nullptr, static_cast<const short*>(x), nullptr, static_cast<int>(batch),
        0, static_cast<int>(k), nullptr, RowBytes(T, k), nullptr, nullptr, 0,
        nullptr, p);
  };
  // The same tile sizes HalfMultiply picks.
  const auto by_size = [&]<GgmlType T>() {
    if (small)
      run.template operator()<T, 64>();
    else if (batch <= 128)
      run.template operator()<T, 128>();
    else
      run.template operator()<T, 256>();
  };
  type == GgmlType::kQ8_0 ? by_size.template operator()<GgmlType::kQ8_0>()
                          : by_size.template operator()<GgmlType::kBF16>();
}

void HalfMultiply(GgmlType type, const void* w, const void* x, void* y,
                  std::size_t batch, std::size_t m, std::size_t k,
                  const float* gate, const void* lora_b, const void* lora_x,
                  std::size_t lora_k) {
  if (!HalfReads(type))
    throw std::invalid_argument(
        "16-bit multiply reads Q8_0 and BF16 weights, not " +
        std::string(gufo::core::ToString(type)));
  if (k % 64 != 0)
    throw std::invalid_argument("16-bit multiply: rows of " +
                                std::to_string(k) + " " +
                                std::string(gufo::core::ToString(type)) +
                                " weights must be a multiple of 64 long");
  if (lora_b && (!lora_x || lora_k == 0 || lora_k % 64 != 0))
    throw std::invalid_argument(
        "16-bit multiply: the adapter needs its input and a rank that is a "
        "multiple of 64");
  if (type == GgmlType::kQ8_0)
    return Launch<GgmlType::kQ8_0>(w, x, y, batch, m, k, gate, lora_b, lora_x,
                                   lora_k);
  return Launch<GgmlType::kBF16>(w, x, y, batch, m, k, gate, lora_b, lora_x,
                                 lora_k);
}

namespace {

__global__ void Round(const float* x, __half* out, std::size_t count) {
  const std::size_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i < count)
    out[i] = RoundActivation(x[i]);
}

}  // namespace

void HalfRound(const float* x, void* out, std::size_t count) {
  Round<<<(count + 255) / 256, 256>>>(x, static_cast<__half*>(out), count);
}

}  // namespace gufo::models::pplx_decider
