// Data-free rotated W4A4 (Walsh-Hadamard + clipped signed int4) matrix
// multiplication for RDNA 3.5 (gfx1151) iu4 WMMA cores.
//
// Weights are pre-rotated offline in kW4Block-wide blocks and stored in GGUF as
// GGML_TYPE_I32 ([k_pad/8, m], 8 signed 4-bit nibbles per word, low nibble
// first) alongside a companion GGML_TYPE_F32 .scale tensor
// ([k_pad/kW4Block, m]), where k_pad = W4PaddedK(k): the input width rounded
// up to a whole block, zero-padded (Flash's 2560 is stored as 3072).
// Activations are rotated and quantized on the fly by W4RotateQuantize,
// sharing one rotated buffer across projections that read the same input
// (e.g. ffn_gate and ffn_up).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "gpu_common.hpp"
#include "w4a4.hpp"

namespace gufo::models::pplx_decider {
namespace {

using v2i = __attribute__((__vector_size__(8))) int;
using v4i = __attribute__((__vector_size__(16))) int;
using v8i = __attribute__((__vector_size__(32))) int;

static_assert(kW4Block == 1024,
              "Fwht1024Quant4 is specialized for kW4Block=1024");

// Two Walsh-Hadamard stages over four values held by one thread.
__device__ __forceinline__ void Butterfly4(float (&r)[4]) {
  const float a = r[0] + r[1];
  const float b = r[0] - r[1];
  const float c = r[2] + r[3];
  const float d = r[2] - r[3];
  r[0] = a + c;
  r[1] = b + d;
  r[2] = a - c;
  r[3] = b - d;
}

// Fast normalized 1024-point Walsh-Hadamard transform + clipped per-block
// signed int4 quantization. One 256-thread block (8 waves x 4 elems/thread)
// per kW4Block-wide slice; elements with col >= k are zero-padded in registers.
__launch_bounds__(256) __global__
    void Fwht1024Quant4(const _Float16* __restrict__ x_in,
                        unsigned char* __restrict__ xq, float* __restrict__ xs,
                        std::size_t k, std::size_t k_pad, float clip) {
  constexpr int kThreads = 256;
  constexpr int kWaves = kThreads / 32;
  constexpr int kPerThread = static_cast<int>(kW4Block) / kThreads;
  constexpr int kWaveSpan = static_cast<int>(kW4Block) / kWaves;  // 128
  constexpr int kLdsStride = kWaveSpan + 4;  // +4 floats avoids bank conflicts
  constexpr std::size_t kPackedBytes = kW4Block / 2;
  constexpr int kPackedWords = static_cast<int>(kPackedBytes / 4);
  constexpr float kInvSqrt1024 = 0.03125F;  // 1 / sqrt(1024)

  // Phase 1 writes s[w][j*32 + lane]; phase 2 reads s[4*upper + j][col]
  // (bank-conflict-free in both phases). Later aliased as a 512-byte nibble
  // staging buffer.
  __shared__ float s[kWaves][kLdsStride];
  __shared__ float wmax[kWaves];

  const std::size_t blk = blockIdx.x;
  const std::size_t blocks_per_row = k_pad / kW4Block;
  const std::size_t row = blk / blocks_per_row;
  const std::size_t col_blk = blk % blocks_per_row;
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;

  float r[kPerThread];
  const _Float16* p = x_in + (row * k);
  const std::size_t col0 = (col_blk * kW4Block) + (w * kWaveSpan);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const std::size_t col = col0 + (j * 32) + lane;
    r[j] = (col < k) ? static_cast<float>(p[col]) : 0.0F;
  }

  // Stages 0..4 (strides 1, 2, 4, 8, 16) via wave32 shfl_xor.
#pragma unroll
  for (int d = 1; d <= 16; d <<= 1) {
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      const float o = __shfl_xor(r[j], d);
      r[j] = (lane & d) ? (o - r[j]) : (r[j] + o);
    }
  }
  // Stages 5..6 (strides 32, 64) in registers.
  Butterfly4(r);

  // Transpose via LDS (zero bank conflicts).
#pragma unroll
  for (int j = 0; j < kPerThread; ++j)
    s[w][(j * 32) + lane] = r[j];
  __syncthreads();

  // Stages 7..9 (strides 128, 256, 512) + 1/sqrt(1024) normalization.
  const int upper = (lane >> 4) & 1;
  const int col = (w * 16) + (lane & 15);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j)
    r[j] = s[(4 * upper) + j][col];
  Butterfly4(r);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const float o = __shfl_xor(r[j], 16);
    r[j] = ((lane & 16) ? (o - r[j]) : (r[j] + o)) * kInvSqrt1024;
  }

  // Block absmax reduction. The barrier also ensures all reads of `s` finish
  // before `s` is reused as the nibble packing buffer `sb`.
  float am =
      fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    am = fmaxf(am, __shfl_xor(am, d));
  if (lane == 0)
    wmax[w] = am;
  __syncthreads();

  float amax = wmax[0];
#pragma unroll
  for (int i = 1; i < kWaves; ++i)
    amax = fmaxf(amax, wmax[i]);
  const float scale = fmaxf(amax, 1e-12F) * clip / 7.0F;
  const float inv = 1.0F / scale;
  if (tid == 0)
    xs[blk] = scale;

  // Pack adjacent (col, col^1) nibbles into LDS and coalesce-write
  // kPackedBytes.
  auto* sb = reinterpret_cast<unsigned char*>(s);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int q = min(7, max(-8, __float2int_rn(r[j] * inv)));
    const int q_other = __shfl_xor(q, 1);
    if ((lane & 1) == 0) {
      sb[(((4 * upper) + j) * (kWaveSpan / 2)) + (col >> 1)] =
          static_cast<unsigned char>((q & 15) | ((q_other & 15) << 4));
    }
  }
  __syncthreads();
  if (tid < kPackedWords) {
    reinterpret_cast<std::uint32_t*>(xq + (blk * kPackedBytes))[tid] =
        reinterpret_cast<const std::uint32_t*>(sb)[tid];
  }
}

// Tail-safe double-buffered per-kW4Block iu4 WMMA GEMM.
//   BM=128, BN=256, BK=8, Threads=512 (batch > 128): high throughput
//   BM=128, BN=128, BK=4, Threads=256 (batch <= 128): low padding on short
//   prompts
// The large tile fits 2 workgroups per WGP: ~190 VGPRs allow 8 waves/SIMD
// (16 waves per group, 4 per SIMD) and 2 x 52.7 KB LDS fits in 128 KB
// (-Rpass-analysis=kernel-resource-usage, ROCm clang 24 / TheRock 10.1).
// Out-of-bounds rows/tokens clamp to (m-1)/(batch-1) on loads and skip stores.
template<int BM, int BN, int BK, int Threads, bool SwiGLU, bool Lora>
__launch_bounds__(Threads) __global__
    void Gemm4Wmma(const unsigned char* __restrict__ wq,
                   const float* __restrict__ ws,
                   const unsigned char* __restrict__ xq,
                   const float* __restrict__ xs, void* __restrict__ y_out,
                   const float* __restrict__ gate, int batch, int m, int k,
                   const std::uint16_t* __restrict__ lora_b,
                   const _Float16* __restrict__ lora_x, int lora_k) {
  constexpr int Waves = Threads / 32;
  constexpr int WN = (BN == 256) ? 4 : 2;
  constexpr int RW = Waves / WN;
  constexpr int WRS = BM / 16 / RW;
  constexpr int WTS = BN / 16 / WN;
  constexpr int kStepsPerBlk = static_cast<int>(kW4Block / 16);
  constexpr int kTilesPerBlk = kStepsPerBlk / BK;
  static_assert(WRS * RW * 16 == BM && WTS * WN * 16 == BN);
  static_assert(kStepsPerBlk % BK == 0);

  // +2 v2i padding (+16 B) breaks 4/8-way LDS bank aliasing across ks.
  // When Lora is active, the same LDS is reused for the BF16 LoRA epilogue.
  __shared__ __align__(16) union {
    struct {
      v2i a[2][BK][BM + 2];
      v2i b[2][BK][BN + 2];
    } w4;
    struct {
      _Float16 a[BM][16 + 8];
      _Float16 b[BN][16 + 8];
    } lora;
  } smem;
  __shared__ float s_sa[2][BM];
  __shared__ float s_sb[2][BN];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / 32;
  const int lane = tid % 32;
  const int sl = lane & 15;
  const int hi = lane / 16;
  const int wr = wave / WN;
  const int wt = wave % WN;

  // Same 8-row-tile swizzle as HalfGemm for MALL reuse.
  const unsigned first = (blockIdx.y >> 3) << 3;
  const unsigned within = ((blockIdx.y & 7) * gridDim.x) + blockIdx.x;
  const unsigned rows = min(8U, gridDim.y - first);
  const int r_block = static_cast<int>(first + (within % rows)) * BM;
  const int t_block = static_cast<int>(within / rows) * BN;

  const int nblk = k / static_cast<int>(kW4Block);
  // Each thread loads two neighbouring k steps (16 bytes) of a row at once.
  constexpr int kPairs = BK / 2;
  constexpr int kALoads = (BM * kPairs) / Threads;
  constexpr int kBLoads = (BN * kPairs) / Threads;
  static_assert(BK % 2 == 0 && kALoads * Threads == BM * kPairs &&
                kBLoads * Threads == BN * kPairs);
  constexpr int kRowStride = Threads / kPairs;
  const int ks = (tid % kPairs) * 2;
  const int base_row = tid / kPairs;

  const auto clamped_r = [&](int r) { return min(r_block + r, m - 1); };
  const auto clamped_t = [&](int t) { return min(t_block + t, batch - 1); };

  const auto fetch_regs = [&](v4i(&wa)[kALoads], v4i(&xb)[kBLoads], int ks0) {
    const int kk = ks0 + ks;
#pragma unroll
    for (int a = 0; a < kALoads; ++a) {
      const int r = base_row + (a * kRowStride);
      wa[a] = *reinterpret_cast<const v4i*>(
          wq + (static_cast<std::size_t>(clamped_r(r)) * (k / 2)) + (kk * 8));
    }
#pragma unroll
    for (int b = 0; b < kBLoads; ++b) {
      const int t = base_row + (b * kRowStride);
      xb[b] = *reinterpret_cast<const v4i*>(
          xq + (static_cast<std::size_t>(clamped_t(t)) * (k / 2)) + (kk * 8));
    }
  };
  const auto store_regs = [&](int stage, const v4i(&wa)[kALoads],
                              const v4i(&xb)[kBLoads]) {
#pragma unroll
    for (int a = 0; a < kALoads; ++a) {
      const int r = base_row + (a * kRowStride);
      smem.w4.a[stage][ks][r] = v2i{wa[a][0], wa[a][1]};
      smem.w4.a[stage][ks + 1][r] = v2i{wa[a][2], wa[a][3]};
    }
#pragma unroll
    for (int b = 0; b < kBLoads; ++b) {
      const int t = base_row + (b * kRowStride);
      smem.w4.b[stage][ks][t] = v2i{xb[b][0], xb[b][1]};
      smem.w4.b[stage][ks + 1][t] = v2i{xb[b][2], xb[b][3]};
    }
  };

  v8f acc[WRS][WTS] = {};
  const int ksteps = k / 16;
  int stage = 0;

  v4i wa[kALoads], xb[kBLoads];

  // Prime stage 0 and block-0 scales.
  fetch_regs(wa, xb, 0);
  store_regs(0, wa, xb);
  if (tid < BM)
    s_sa[0][tid] = ws[static_cast<std::size_t>(clamped_r(tid)) * nblk];
  if (tid < BN)
    s_sb[0][tid] = xs[static_cast<std::size_t>(clamped_t(tid)) * nblk];
  __syncthreads();

  for (int blk = 0; blk < nblk; ++blk) {
    v8i whole[WRS][WTS] = {};
    const int s_stage = blk & 1;
    const int ks_base = blk * kStepsPerBlk;

    for (int t = 0; t < kTilesPerBlk; ++t) {
      const int ks0 = ks_base + (t * BK);
      const int next_ks = ks0 + BK;
      const int cur = stage;
      const int nxt = stage ^ 1;

      if (next_ks < ksteps)
        fetch_regs(wa, xb, next_ks);

#pragma unroll
      for (int s = 0; s < BK; ++s) {
        v2i a_frag[WRS];
#pragma unroll
        for (int i = 0; i < WRS; ++i)
          a_frag[i] = smem.w4.a[cur][s][((wr * WRS + i) * 16) + sl];
#pragma unroll
        for (int j = 0; j < WTS; ++j) {
          const v2i b_frag = smem.w4.b[cur][s][((wt * WTS + j) * 16) + sl];
          // The two `true`s are A_sign and B_sign: both operands are signed
          // nibbles in [-8, 7], not negation flags.
#pragma unroll
          for (int i = 0; i < WRS; ++i)
            whole[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                true, b_frag, true, a_frag[i], whole[i][j], false);
        }
      }

      if (next_ks < ksteps) {
        store_regs(nxt, wa, xb);
        if (t == kTilesPerBlk - 1 && blk + 1 < nblk) {
          const int ns = (blk + 1) & 1;
          if (tid < BM)
            s_sa[ns][tid] =
                ws[(static_cast<std::size_t>(clamped_r(tid)) * nblk) + blk + 1];
          if (tid < BN)
            s_sb[ns][tid] =
                xs[(static_cast<std::size_t>(clamped_t(tid)) * nblk) + blk + 1];
        }
        __syncthreads();
        stage = nxt;
      }
    }

    // Flush per-block integer sums into FP32 (zero extra barrier).
#pragma unroll
    for (int i = 0; i < WRS; ++i) {
      const float sa = s_sa[s_stage][((wr * WRS + i) * 16) + sl];
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const float sb = s_sb[s_stage][((wt * WTS + j) * 16) + (2 * l) + hi];
          acc[i][j][l] =
              fmaf(static_cast<float>(whole[i][j][l]), sa * sb, acc[i][j][l]);
        }
      }
    }
  }

  // Optional locate-adapter LoRA B * lora_x epilogue (rank lora_k, BF16 *
  // FP16).
  if constexpr (Lora) {
    __syncthreads();  // smem.w4 is dead; reuse union for smem.lora
    const int lsteps = lora_k / 16;
    for (int ls = 0; ls < lsteps; ++ls) {
      if (tid < BM) {
        const std::uint16_t* bp =
            lora_b + (static_cast<std::size_t>(clamped_r(tid)) * lora_k) +
            (ls * 16);
#pragma unroll
        for (int j = 0; j < 16; ++j)
          smem.lora.a[tid][j] = static_cast<_Float16>(
              __uint_as_float(static_cast<std::uint32_t>(bp[j]) << 16));
      }
      if (tid < BN) {
        const _Float16* xp =
            lora_x + (static_cast<std::size_t>(clamped_t(tid)) * lora_k) +
            (ls * 16);
        auto* dst = reinterpret_cast<uint4*>(&smem.lora.b[tid][0]);
        const auto* src = reinterpret_cast<const uint4*>(xp);
        dst[0] = src[0];
        dst[1] = src[1];
      }
      __syncthreads();

      struct Frag {
        v16h v;
      } a[WRS];
#pragma unroll
      for (int i = 0; i < WRS; ++i)
        a[i].v = LoadHalf16(&smem.lora.a[((wr * WRS + i) * 16) + sl][0]);
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const v16h b = LoadHalf16(&smem.lora.b[((wt * WTS + j) * 16) + sl][0]);
#pragma unroll
        for (int i = 0; i < WRS; ++i)
          acc[i][j] =
              __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, a[i].v, acc[i][j]);
      }
      __syncthreads();
    }
  }

  auto* y_f32 = static_cast<float*>(y_out);
  auto* y_f16 = static_cast<__half*>(y_out);
#pragma unroll
  for (int i = 0; i < WRS; ++i) {
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int r = r_block + ((wr * WRS + i) * 16) + sl;
      const int t0 = t_block + ((wt * WTS + j) * 16);
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int token = t0 + (2 * l) + hi;
        if (r >= m || token >= batch)
          continue;
        const std::size_t at = (static_cast<std::size_t>(token) * m) + r;
        if constexpr (SwiGLU) {
          const float g = gate[at];
          const float sig = 1.0F / (1.0F + expf(-g));
          y_f16[at] = RoundActivation(__fmul_rn(g * sig, acc[i][j][l]));
        } else {
          y_f32[at] = acc[i][j][l];
        }
      }
    }
  }
}

}  // namespace

void W4RotateQuantize(const void* x_fp16, void* xq, float* xs,
                      std::size_t batch, std::size_t k, float clip) {
  if (batch == 0)
    return;
  if (k == 0)
    throw std::invalid_argument("W4RotateQuantize: k must be positive");
  const std::size_t k_pad = W4PaddedK(k);
  const std::size_t blocks = batch * (k_pad / kW4Block);
  Fwht1024Quant4<<<static_cast<unsigned>(blocks), 256>>>(
      static_cast<const _Float16*>(x_fp16), static_cast<unsigned char*>(xq), xs,
      k, k_pad, clip);
}

void W4Multiply(const void* wq, const float* ws, const void* xq,
                const float* xs, void* y, std::size_t batch, std::size_t m,
                std::size_t k, const float* gate, const void* lora_b,
                const void* lora_x, std::size_t lora_k) {
  if (batch == 0)
    return;
  if (m == 0 || m % 128 != 0 || k == 0 || k % kW4Block != 0)
    throw std::invalid_argument("W4Multiply: m (" + std::to_string(m) +
                                ") must be a multiple of 128 and k (" +
                                std::to_string(k) + ") a multiple of " +
                                std::to_string(kW4Block));
  if (lora_b && (!lora_x || lora_k == 0 || lora_k % 16 != 0))
    throw std::invalid_argument(
        "W4Multiply: LoRA adapter needs its input and a rank that is a "
        "multiple of 16");
  if (reinterpret_cast<std::uintptr_t>(wq) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(xq) % 16 != 0)
    throw std::invalid_argument(
        "W4Multiply: weights and input must start on a 16-byte boundary");

  const auto* w = static_cast<const unsigned char*>(wq);
  const auto* x = static_cast<const unsigned char*>(xq);
  const auto* lb = static_cast<const std::uint16_t*>(lora_b);
  const auto* lx = static_cast<const _Float16*>(lora_x);
  const int b = static_cast<int>(batch);
  const int rows = static_cast<int>(m);
  const int cols = static_cast<int>(k);
  const int rank = static_cast<int>(lora_k);

  const auto launch = [&]<bool SwiGLU, bool Lora>() {
    if (batch <= 128) {
      const dim3 grid(static_cast<unsigned>((batch + 127) / 128),
                      static_cast<unsigned>((m + 127) / 128));
      Gemm4Wmma<128, 128, 4, 256, SwiGLU, Lora>
          <<<grid, 256>>>(w, ws, x, xs, y, gate, b, rows, cols, lb, lx, rank);
    } else {
      const dim3 grid(static_cast<unsigned>((batch + 255) / 256),
                      static_cast<unsigned>((m + 127) / 128));
      Gemm4Wmma<128, 256, 8, 512, SwiGLU, Lora>
          <<<grid, 512>>>(w, ws, x, xs, y, gate, b, rows, cols, lb, lx, rank);
    }
  };
  if (gate)
    lora_b ? launch.template operator()<true, true>()
           : launch.template operator()<true, false>();
  else
    lora_b ? launch.template operator()<false, true>()
           : launch.template operator()<false, false>();
}

}  // namespace gufo::models::pplx_decider
