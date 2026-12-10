#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/families/qwen/kernels/ops/token.hpp>
#include <map>
#include <stdexcept>
#include <string>

#include "engine.hpp"
#include "half.hpp"
#include "vision/device_input.hpp"

namespace gufo::models::pplx_decider {
namespace {

// The two models: pplx-decider-v1.3 (Qwen3.8-27B) and pplx-decider-flash-v1.3
// (Qwen3.5-4B). They differ only in these sizes; the probe accepts no others.
// Kernels and the forward pass are compiled once per shape, so each model runs
// code with its sizes fixed.
struct Shape27B {
  static constexpr std::size_t kLayers = 64, kHidden = 5120, kFfn = 17408,
                               kHeads = 24, kValueHeads = 48;
};
struct ShapeFlash {
  static constexpr std::size_t kLayers = 32, kHidden = 2560, kFfn = 9216,
                               kHeads = 16, kValueHeads = 32;
};
constexpr std::size_t kKvHeads = 4;
constexpr std::size_t kHeadDim = 256;
constexpr std::size_t kRotary = 64;
constexpr float kRopeTheta = 1e7F;
constexpr float kEps = 1e-6F;
constexpr std::size_t kDim = 128;      // recurrent key and value size
constexpr std::size_t kKeyHeads = 16;  // recurrent
constexpr std::size_t kConv = 4;
template<class S>
constexpr std::size_t AttentionOf = S::kHeads * kHeadDim;
template<class S>
constexpr std::size_t InnerOf = S::kValueHeads * kDim;  // recurrent
template<class S>
constexpr std::size_t QkvOf = (2 * kKeyHeads * kDim) + InnerOf<S>;
// gate_values holds the attention gate or the recurrent gate.
static_assert(AttentionOf<Shape27B> == InnerOf<Shape27B>);
static_assert(AttentionOf<ShapeFlash> == InnerOf<ShapeFlash>);

// The same sizes, for code that runs once per load.
struct Sizes {
  std::size_t layers, hidden, ffn, heads, value_heads, attention, inner, qkv;
};
template<class S>
constexpr Sizes SizesOf() {
  return {.layers = S::kLayers,
          .hidden = S::kHidden,
          .ffn = S::kFfn,
          .heads = S::kHeads,
          .value_heads = S::kValueHeads,
          .attention = AttentionOf<S>,
          .inner = InnerOf<S>,
          .qkv = QkvOf<S>};
}

// x[head] *= weight / rms(x[head]), in place. One thread block per head.
__global__ void HeadNorm(float* x, const float* weight) {
  float* row = x + (blockIdx.x * kHeadDim);
  float sum = 0.0F;
  for (std::size_t i = 0; i < kHeadDim; ++i)
    sum += row[i] * row[i];
  const float scale = 1.0F / sqrtf((sum / kHeadDim) + kEps);
  __syncthreads();  // every thread reads the whole row before any writes
  row[threadIdx.x] *= weight[threadIdx.x] * scale;
}

using Half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// Rounds keys and values to 16 bits, with zeros up to a multiple of 32 tokens.
__global__ void PackKeysValues(const float* k, const float* v, _Float16* keys,
                               _Float16* values, std::size_t tokens,
                               std::size_t padded) {
  constexpr std::size_t kWidth = kKvHeads * kHeadDim;
  const std::size_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i >= padded * kWidth)
    return;
  const bool live = i < tokens * kWidth;
  keys[i] = live ? static_cast<_Float16>(k[i]) : _Float16{0};
  values[i] = live ? static_cast<_Float16>(v[i]) : _Float16{0};
}

__device__ Half16 LoadHalf16(const _Float16* p) {
  union {
    Half16 all;
    uint4 half[2];
  } u;
  u.half[0] = reinterpret_cast<const uint4*>(p)[0];
  u.half[1] = reinterpret_cast<const uint4*>(p)[1];
  return u.all;
}

// Two-way attention on the GPU's matrix cores, adapted from the DiffusionGemma
// extension's attention.hip (MIT, gufo contributors and
// diffusiongemma-gufo-extension contributors).
//
// A block computes 64 queries of one head and walks the keys 32 at a time, so
// each read of the keys and values serves 64 queries. Wave w holds 16 queries
// (w % 4) and half of the head's 256 columns (w / 4): it computes half of each
// score and half of each result. The running softmax sits in shared memory, so
// no score is ever written to main memory. Inputs and weights have 16 bits;
// scores, sums and results have 32.
template<class S>
__global__ __launch_bounds__(256)
    __attribute__((amdgpu_waves_per_eu(4))) void AttentionKernel(
        const float* query, const _Float16* keys, const _Float16* values,
        float* out, std::size_t tokens, std::size_t padded,
        const int* segments) {
  constexpr std::size_t kHeads = S::kHeads;
  constexpr int kQueries = 64;
  constexpr int kTile = 32;  // keys per step
  constexpr int kSlice = kHeadDim / 2;
  constexpr int kChunks = kSlice / 16;
  constexpr int kLoads = kTile * kHeadDim / 8 / 256;  // 16-byte reads per lane
  // The paddings avoid bank conflicts.
  __shared__ __align__(16) _Float16 k_tile[kTile][kHeadDim + 8];
  __shared__ __align__(16) _Float16 v_tile[kHeadDim][kTile + 8];
  __shared__ __align__(16) _Float16 weights[kQueries][kTile + 8];
  __shared__ float partial[2][kQueries][kTile + 1];
  __shared__ float best[kQueries], sum[kQueries], shrink[kQueries];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int group = (tid / 32) % 4;
  const int part = tid / 128;
  const std::size_t head = blockIdx.y;
  const std::size_t kv_head = head / (kHeads / kKvHeads);
  const std::size_t first = blockIdx.x * kQueries;
  const auto query_row = [&](int q) {
    return ((((first + q) * kHeads) + head) * kHeadDim) + (part * kSlice);
  };
  if (tid < kQueries) {
    best[tid] = -INFINITY;
    sum[tid] = 0.0F;
  }

  Half16 q[kChunks] = {};
  const int own = (group * 16) + (lane % 16);
  if (first + own < tokens)
    for (int c = 0; c < kChunks; ++c)
      for (int i = 0; i < 16; ++i)
        q[c][i] = static_cast<_Float16>(query[query_row(own) + (c * 16) + i]);
  Float8 result[kChunks] = {};

  // The next keys and values load while the current ones are used.
  uint4 k_next[kLoads], v_next[kLoads];
  const auto fetch = [&](std::size_t base) {
    for (int l = 0; l < kLoads; ++l) {
      const int i = (l * 256) + tid;
      const auto at = [&](int key, int column) {
        return ((((base + key) * kKvHeads) + kv_head) * kHeadDim) +
               (column * 8);
      };
      k_next[l] = *reinterpret_cast<const uint4*>(
          keys + at(i / (kHeadDim / 8), i % (kHeadDim / 8)));
      // Neighbouring lanes take neighbouring keys, so the transposed writes
      // below hit different banks.
      v_next[l] =
          *reinterpret_cast<const uint4*>(values + at(i % kTile, i / kTile));
    }
  };
  fetch(0);
  for (std::size_t base = 0; base < padded; base += kTile) {
    __syncthreads();
    for (int l = 0; l < kLoads; ++l) {
      const int i = (l * 256) + tid;
      *reinterpret_cast<uint4*>(
          &k_tile[i / (kHeadDim / 8)][(i % (kHeadDim / 8)) * 8]) = k_next[l];
      const auto* v = reinterpret_cast<const _Float16*>(&v_next[l]);
      for (int j = 0; j < 8; ++j)
        v_tile[((i / kTile) * 8) + j][i % kTile] = v[j];
    }
    __syncthreads();
    if (base + kTile < padded)
      fetch(base + kTile);

    for (int h = 0; h < kTile / 16; ++h) {
      Float8 scores = {};
      for (int c = 0; c < kChunks; ++c)
        scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            q[c],
            LoadHalf16(
                &k_tile[(h * 16) + (lane % 16)][(part * kSlice) + (c * 16)]),
            scores);
      for (int i = 0; i < 8; ++i)
        partial[part][(group * 16) + (2 * i) + (lane / 16)]
               [(h * 16) + (lane % 16)] = scores[i];
    }
    __syncthreads();

    // Softmax: four lanes per query, eight keys per lane.
    {
      const int row = tid / 4;
      const int offset = (tid % 4) * 8;
      const float scale = 1.0F / sqrtf(float{kHeadDim});
      // Isolated layout: a question sees the context and itself; the context
      // sees everything. Without segments every token sees every token.
      const int own_segment =
          segments && first + row < tokens ? segments[first + row] : -1;
      float total[8];
      float next = best[row];
      for (int i = 0; i < 8; ++i) {
        const std::size_t key = base + offset + i;
        const bool seen =
            key < tokens && (own_segment < 0 || segments[key] < 0 ||
                             segments[key] == own_segment);
        total[i] =
            seen ? (partial[0][row][offset + i] + partial[1][row][offset + i]) *
                       scale
                 : -INFINITY;
        next = fmaxf(next, total[i]);
      }
      next = fmaxf(next, __shfl_xor(next, 1, 32));
      next = fmaxf(next, __shfl_xor(next, 2, 32));
      float added = 0.0F;
      for (int i = 0; i < 8; ++i) {
        // The sum uses the rounded weights, as the values do.
        const auto w = static_cast<_Float16>(expf(total[i] - next));
        weights[row][offset + i] = w;
        added += static_cast<float>(w);
      }
      added += __shfl_xor(added, 1, 32);
      added += __shfl_xor(added, 2, 32);
      if (tid % 4 == 0) {
        shrink[row] = expf(best[row] - next);
        sum[row] = (sum[row] * shrink[row]) + added;
      }
      __syncthreads();
      if (tid % 4 == 0)
        best[row] = next;
    }
    Half16 w[kTile / 16];
    for (int h = 0; h < kTile / 16; ++h)
      w[h] = LoadHalf16(&weights[own][h * 16]);
    for (int c = 0; c < kChunks; ++c) {
      for (int i = 0; i < 8; ++i)
        result[c][i] *= shrink[(group * 16) + (2 * i) + (lane / 16)];
      for (int h = 0; h < kTile / 16; ++h)
        result[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            w[h],
            LoadHalf16(
                &v_tile[(part * kSlice) + (c * 16) + (lane % 16)][h * 16]),
            result[c]);
    }
  }
  for (int i = 0; i < 8; ++i) {
    const int row = (group * 16) + (2 * i) + (lane / 16);
    if (first + row < tokens)
      for (int c = 0; c < kChunks; ++c)
        out[query_row(row) + (c * 16) + (lane % 16)] = result[c][i] / sum[row];
  }
}

__device__ float Silu(float x) {
  return x / (1.0F + expf(-x));
}

// Each channel mixes a token with the three before it, then SiLU. In the
// isolated layout (starts given), a token's block starts at starts[token]; a
// question's taps before its start read the context's last tokens, as
// Perplexity's fast.py does, and the context's taps stop at token 0.
template<class S>
__global__ void Convolve(const float* in, const float* weight, float* out,
                         std::size_t tokens, const int* starts,
                         std::size_t context) {
  constexpr std::size_t kQkv = QkvOf<S>;
  const std::size_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i >= tokens * kQkv)
    return;
  const std::size_t token = i / kQkv;
  const std::size_t channel = i % kQkv;
  const std::size_t start =
      starts ? static_cast<std::size_t>(starts[token]) : 0;
  float sum = 0.0F;
  for (std::size_t back = 0; back < kConv; ++back) {
    std::size_t from = token - back;
    if (back > token - start) {
      const std::size_t before = back - (token - start);
      if (start == 0 || before > context)
        break;
      from = context - before;
    }
    sum += in[(from * kQkv) + channel] *
           weight[(channel * kConv) + kConv - 1 - back];
  }
  out[i] = Silu(sum);
}

// Scales every query to length 1/sqrt(kDim) and every key to length 1.
template<class S>
__global__ void UnitVectors(float* qkv) {
  constexpr std::size_t kQkv = QkvOf<S>;
  const std::size_t token = blockIdx.x / (2 * kKeyHeads);
  const std::size_t head = blockIdx.x % (2 * kKeyHeads);
  float* row = qkv + (token * kQkv) + (head * kDim);
  float sum = 0.0F;
  for (std::size_t i = 0; i < kDim; ++i)
    sum += row[i] * row[i];
  __syncthreads();  // every thread reads the whole row before any writes
  const float size = head < kKeyHeads ? 1.0F / sqrtf(float{kDim}) : 1.0F;
  row[threadIdx.x] *= size / sqrtf(sum + kEps);
}

// The gated delta memory. Each head keeps a 128x128 matrix S and walks the
// tokens in order: S *= alpha; S += beta * (v - S k) k'; out = S q.
// DeltaRates first turns alpha and beta into what each token multiplies by.
template<class S>
__global__ void DeltaRates(float* alpha, float* beta, const float* a,
                           const float* dt, std::size_t count) {
  constexpr std::size_t kValueHeads = S::kValueHeads;
  const std::size_t i = (std::size_t{blockIdx.x} * blockDim.x) + threadIdx.x;
  if (i >= count)
    return;
  const std::size_t head = i % kValueHeads;
  alpha[i] = expf(a[head] * log1pf(expf(alpha[i] + dt[head])));
  beta[i] = 1.0F / (1.0F + expf(-beta[i]));
}

// Adds x over the four neighboring lanes that share a row.
__device__ __forceinline__ float AddFour(float x) {
  x += __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0x161,
                                         0xF, 0xF, false));
  x += __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0x162,
                                         0xF, 0xF, false));
  return x;
}

// One block per head. Four lanes share a row of memory, each holding 32 of its
// 128 numbers in registers, for two rows at once (gufo's row split).
// With spans, block row y walks spans[2y + 1] tokens from spans[2y]; without,
// all tokens. The memory starts from `init` (FP32, [head][row][column]) or
// zeros, and is written to `save` at the end when given.
template<class S>
__launch_bounds__(256) __global__
    void DeltaMemory(const float* __restrict__ qkv,
                     const float* __restrict__ decays,
                     const float* __restrict__ rates, float* __restrict__ out,
                     int tokens, const int* __restrict__ spans,
                     const float* __restrict__ init, float* __restrict__ save) {
  constexpr std::size_t kQkv = QkvOf<S>;
  constexpr std::size_t kValueHeads = S::kValueHeads;
  constexpr std::size_t kInner = InnerOf<S>;
  const int head = static_cast<int>(blockIdx.x);
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int part = (lane & 3) * 8;
  const int row = (wave * 16) + (lane >> 2);
  std::size_t first = 0;
  if (spans) {
    first = static_cast<std::size_t>(spans[2 * blockIdx.y]);
    tokens = spans[(2 * blockIdx.y) + 1];
  }
  const float* q_at = qkv + (first * kQkv) + ((head % kKeyHeads) * kDim);
  const float* k_at = q_at + (kKeyHeads * kDim);
  const float* v_at =
      qkv + (first * kQkv) + (2 * kKeyHeads * kDim) + (head * kDim);
  const float* decay_at = decays + (first * kValueHeads) + head;
  const float* rate_at = rates + (first * kValueHeads) + head;
  float* out_at = out + (first * kInner) + (head * kDim);
  const auto stored = [&](int r) {
    return ((((head * kDim) + row + (r * 8)) * kDim) / 4) + part;
  };
  float4 memory[2][8];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      memory[r][i] = init ? reinterpret_cast<const float4*>(init)[stored(r) + i]
                          : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (int t = 0; t < tokens; ++t) {
    float4 q[8];
    float4 k[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = reinterpret_cast<const float4*>(q_at)[part + i];
      k[i] = reinterpret_cast<const float4*>(k_at)[part + i];
    }
    const float decay = *decay_at;
    const float rate = *rate_at;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float found = 0.0F;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 m = memory[r][i];
        found +=
            (m.x * k[i].x) + (m.y * k[i].y) + (m.z * k[i].z) + (m.w * k[i].w);
      }
      found = AddFour(found);
      const float change = (v_at[row + (r * 8)] - (decay * found)) * rate;
      float sum = 0.0F;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4 m = memory[r][i];
        m.x = (m.x * decay) + (change * k[i].x);
        m.y = (m.y * decay) + (change * k[i].y);
        m.z = (m.z * decay) + (change * k[i].z);
        m.w = (m.w * decay) + (change * k[i].w);
        memory[r][i] = m;
        sum +=
            (m.x * q[i].x) + (m.y * q[i].y) + (m.z * q[i].z) + (m.w * q[i].w);
      }
      sum = AddFour(sum);
      if (part == 0)
        out_at[row + (r * 8)] = sum;
    }
    q_at += kQkv;
    k_at += kQkv;
    v_at += kQkv;
    decay_at += kValueHeads;
    rate_at += kValueHeads;
    out_at += kInner;
  }
  if (save)
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        reinterpret_cast<float4*>(save)[stored(r) + i] = memory[r][i];
}

// Puts `row` at every token equal to `token`: the locate marker's embedding.
template<class S>
__global__ void SetRows(float* x, const std::uint32_t* ids, std::uint32_t token,
                        const float* row, std::size_t tokens) {
  constexpr std::size_t kHidden = S::kHidden;
  const std::size_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i < tokens * kHidden && ids[i / kHidden] == token)
    x[i] = row[i % kHidden];
}

unsigned Blocks(std::size_t items, std::size_t size) {
  return static_cast<unsigned>((items + size - 1) / size);
}

// The locate adapter's change to one weight: B times A, rank kRank, in BF16.
constexpr std::size_t kRank = 64;
struct Lora {
  void* a = nullptr;  // [kRank][in]
  void* b = nullptr;  // [out][kRank]
};

struct Weight {
  gufo::core::GgmlType type{};
  void* data = nullptr;
  Lora lora;
  const float* floats() const { return static_cast<const float*>(data); }
};

struct Layer {
  Weight attn_norm, ffn_norm, ffn_gate, ffn_up, ffn_down;
  Weight q, k, v, output, q_norm, k_norm;                 // attention
  Weight qkv, gate, alpha, beta, a, dt, conv, norm, out;  // recurrent
};

float FromBf16(std::uint16_t x) {
  return __bfloat162float(std::bit_cast<__hip_bfloat16>(x));
}

// Rounds to the nearest BF16, ties to even.
std::uint16_t ToBf16(float x) {
  return std::bit_cast<std::uint16_t>(__float2bfloat16(x));
}

// The listed rows of x + y after the final norm (sum of squares in double,
// as in Normed), one block per row, into out in list order. With head
// ([hidden][width], then bias), each row times head plus bias instead.
// `norm` is the final norm's weight.
__global__ __launch_bounds__(256) void NormRows(const float* x, const float* y,
                                                const std::uint32_t* rows,
                                                const float* norm,
                                                const float* head, float* out,
                                                unsigned hidden,
                                                unsigned width) {
  extern __shared__ float row[];
  __shared__ double part[256];
  const std::size_t from = std::size_t{rows[blockIdx.x]} * hidden;
  double sum = 0.0;
  for (unsigned i = threadIdx.x; i < hidden; i += 256) {
    row[i] = x[from + i] + y[from + i];
    sum += double{row[i]} * row[i];
  }
  part[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned half = 128; half > 0; half >>= 1) {
    if (threadIdx.x < half)
      part[threadIdx.x] += part[threadIdx.x + half];
    __syncthreads();
  }
  const float scale =
      1.0F / std::sqrt(static_cast<float>(part[0] / hidden) + kEps);
  for (unsigned i = threadIdx.x; i < hidden; i += 256)
    row[i] = row[i] * scale * norm[i];
  __syncthreads();
  float* const to = out + std::size_t{blockIdx.x} * width;
  for (unsigned t = threadIdx.x; t < width; t += 256) {
    if (!head) {
      to[t] = row[t];
      continue;
    }
    float acc = 0.0F;
    for (unsigned i = 0; i < hidden; ++i)
      acc += row[i] * head[(std::size_t{i} * width) + t];
    to[t] = acc + head[(std::size_t{hidden} * width) + t];
  }
}

}  // namespace

struct Engine::Impl {
  std::shared_ptr<const gufo::core::GgufReader> reader;
  std::shared_ptr<const vision_copy::PictureEncoder> encoder;
  vision_copy::DeviceInput images;
  std::size_t capacity;
  std::vector<void*> owned;
  std::unique_ptr<gufo::hip::WeightUpload> upload;
  Weight embedding;
  Sizes s{};
  std::vector<Layer> layers;
  const float* output_norm = nullptr;
  const std::uint16_t* output = nullptr;
  std::uint32_t* ids = nullptr;
  float *x, *y, *q, *k, *v, *gate_values, *wide, *mixed, *alpha, *beta;
  _Float16* packed = nullptr;  // keys, then values
  float* ffn_gate = nullptr;
  _Float16* ffn_up = nullptr;  // already gated, so 16-bit
  // The next multiply's input, 16-bit.
  void* input = nullptr;
  // Every weight by its GGUF name, for the adapter.
  std::map<std::string, Weight*> by_name;

  // The isolated layout, set per pass. Off: one block, plain positions.
  bool isolated = false;
  std::size_t context = 0;  // tokens before the first question
  std::size_t questions = 0;
  int* segments = nullptr;  // per token: -1 in the context, else question
  int* starts = nullptr;    // per token: where its block starts
  int* spans = nullptr;     // context, then each question: start, length
  float* memory = nullptr;  // recurrent memory at the context's end
  std::int32_t* positions = nullptr;  // per token: T, H, W
  gufo::models::qwen::vision::DeviceRope* rope = nullptr;

  // The locate adapter, used only in locate passes.
  bool adapted = false;
  std::uint32_t marker = 0;
  float* marker_row = nullptr;
  float* lora_mid = nullptr;      // A times the input
  _Float16* lora_half = nullptr;  // the same, in 16 bits
  // The span head for a locate pass's rows, [hidden][width] then the bias,
  // and a GPU copy of output_norm.
  float* head = nullptr;
  float* final_norm = nullptr;
  std::size_t head_width = 0;

  ~Impl() {
    upload.reset();
    for (void* p : owned)
      hipFree(p);
  }

  void* Allocate(std::size_t bytes) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, bytes));
    owned.push_back(p);
    return p;
  }
  float* Buffer(std::size_t width) {
    return static_cast<float*>(Allocate(capacity * width * sizeof(float)));
  }

  const gufo::core::GgufTensorInfo& Find(const std::string& name,
                                         std::size_t elements) {
    const auto* info = reader->FindTensor(name);
    if (!info || info->ElementCount() != elements)
      throw std::runtime_error("missing or misshapen tensor: " + name);
    return *info;
  }
  // What a tensor is used for decides which formats it may be stored in.
  enum class Use { kMultiply, kFloats, kTable };
  Weight Load(const std::string& name, std::size_t elements,
              Use use = Use::kMultiply) {
    const auto& info = Find(name, elements);
    if (use == Use::kFloats && info.type != gufo::core::GgmlType::kF32)
      throw std::runtime_error("not float32: " + name);
    // Checked here so an unsupported file fails at load, not mid-question.
    if (use == Use::kMultiply && !HalfReads(info.type))
      throw std::runtime_error(
          name + " is stored as " +
          std::string(gufo::core::ToString(info.type)) +
          "; this extension reads Q4_K, Q5_K, Q6_K, Q8_0 and BF16 weights");
    Weight w{info.type, Allocate(info.size_bytes)};
    std::string error;
    if (!upload->CopyMapped(info.data, info.size_bytes, w.data, &error))
      throw std::runtime_error(error);
    return w;
  }

  void LoadLayer(std::size_t i) {
    Layer& l = layers[i];
    const std::string at = "blk." + std::to_string(i) + ".";
    LoadWeights(l, i, at);
    const std::pair<const char*, Weight*> named[] = {
        {"ffn_gate", &l.ffn_gate},  {"ffn_up", &l.ffn_up},
        {"ffn_down", &l.ffn_down},  {"attn_q", &l.q},
        {"attn_k", &l.k},           {"attn_v", &l.v},
        {"attn_output", &l.output}, {"attn_qkv", &l.qkv},
        {"attn_gate", &l.gate},     {"ssm_alpha", &l.alpha},
        {"ssm_beta", &l.beta},      {"ssm_out", &l.out}};
    for (const auto& [name, w] : named)
      if (w->data)
        by_name[at + name + ".weight"] = w;
  }
  void LoadWeights(Layer& l, std::size_t i, const std::string& at) {
    l.attn_norm = Load(at + "attn_norm.weight", s.hidden, Use::kFloats);
    l.ffn_norm =
        Load(at + "post_attention_norm.weight", s.hidden, Use::kFloats);
    l.ffn_gate = Load(at + "ffn_gate.weight", s.hidden * s.ffn);
    l.ffn_up = Load(at + "ffn_up.weight", s.hidden * s.ffn);
    l.ffn_down = Load(at + "ffn_down.weight", s.hidden * s.ffn);
    if (i % 4 == 3) {
      constexpr std::size_t kKv = kKvHeads * kHeadDim;
      l.q = Load(at + "attn_q.weight", s.hidden * 2 * s.attention);
      l.k = Load(at + "attn_k.weight", s.hidden * kKv);
      l.v = Load(at + "attn_v.weight", s.hidden * kKv);
      l.output = Load(at + "attn_output.weight", s.attention * s.hidden);
      l.q_norm = Load(at + "attn_q_norm.weight", kHeadDim, Use::kFloats);
      l.k_norm = Load(at + "attn_k_norm.weight", kHeadDim, Use::kFloats);
      return;
    }
    l.qkv = Load(at + "attn_qkv.weight", s.hidden * s.qkv);
    l.gate = Load(at + "attn_gate.weight", s.hidden * s.inner);
    l.alpha = Load(at + "ssm_alpha.weight", s.hidden * s.value_heads);
    l.beta = Load(at + "ssm_beta.weight", s.hidden * s.value_heads);
    l.a = Load(at + "ssm_a", s.value_heads, Use::kFloats);
    l.dt = Load(at + "ssm_dt.bias", s.value_heads, Use::kFloats);
    l.conv = Load(at + "ssm_conv1d.weight", s.qkv * kConv, Use::kFloats);
    l.norm = Load(at + "ssm_norm.weight", kDim, Use::kFloats);
    l.out = Load(at + "ssm_out.weight", s.inner * s.hidden);
  }

  // out = w times input, which is 16-bit. In a locate pass, plus the
  // adapter's change.
  void MultiplyHalf(const Weight& w, float* out, std::size_t n, std::size_t to,
                    std::size_t from) {
    Multiply(w, input, out, n, to, from);
  }
  // out = w times in; in a locate pass, plus B (A in): the LoRA change,
  // unmerged, at rank kRank. A in is rounded to 16 bits before B, and B is
  // summed in the same multiply as w.
  // With `gate`, out is FP16 silu(gate) * (w times input), the adapter
  // added before gating.
  void Multiply(const Weight& w, const void* in, void* out, std::size_t n,
                std::size_t to, std::size_t from,
                const float* gate = nullptr) {
    if (!adapted || !w.lora.a) {
      HalfMultiply(w.type, w.data, in, out, n, to, from, gate);
      return;
    }
    constexpr auto kBf16 = gufo::core::GgmlType::kBF16;
    HalfMultiply(kBf16, w.lora.a, in, lora_mid, n, kRank, from);
    HalfRound(lora_mid, lora_half, n * kRank);
    HalfMultiply(w.type, w.data, in, out, n, to, from, gate, w.lora.b,
                 lora_half, kRank);
  }

  // Every token looks at every token, before and after it.
  template<class S>
  void Attention(const Layer& l, std::size_t n) {
    constexpr std::size_t kHidden = S::kHidden, kHeads = S::kHeads,
                          kAttention = AttentionOf<S>;
    constexpr std::size_t kKv = kKvHeads * kHeadDim;
    MultiplyHalf(l.q, wide, n, 2 * kAttention, kHidden);
    MultiplyHalf(l.k, k, n, kKv, kHidden);
    MultiplyHalf(l.v, v, n, kKv, kHidden);
    gufo::hip::LaunchBatchedUnpackQG(wide, q, gate_values, n, kHeads, kHeadDim);
    HeadNorm<<<n * kHeads, kHeadDim>>>(q, l.q_norm.floats());
    HeadNorm<<<n * kKvHeads, kHeadDim>>>(k, l.k_norm.floats());
    gufo::hip::LaunchBatchedRoPE(q, k, n, kHeads, kKvHeads, kHeadDim, kRotary,
                                 0, kRopeTheta, nullptr,
                                 isolated ? rope : images.rope());
    const std::size_t padded = (n + 31) / 32 * 32;
    _Float16* values = packed + (padded * kKv);
    PackKeysValues<<<Blocks(padded * kKv, 256), 256>>>(k, v, packed, values, n,
                                                       padded);
    AttentionKernel<S><<<dim3(Blocks(n, 64), kHeads), 256>>>(
        q, packed, values, mixed, n, padded, isolated ? segments : nullptr);
    HalfGate(mixed, gate_values, input, n * kAttention);
    MultiplyHalf(l.output, y, n, kHidden, kAttention);
  }

  // Every token sees itself and the tokens before it.
  template<class S>
  void Recurrent(const Layer& l, std::size_t n) {
    constexpr std::size_t kHidden = S::kHidden, kValueHeads = S::kValueHeads,
                          kInner = InnerOf<S>, kQkv = QkvOf<S>;
    MultiplyHalf(l.qkv, wide, n, kQkv, kHidden);
    MultiplyHalf(l.gate, gate_values, n, kInner, kHidden);
    MultiplyHalf(l.alpha, alpha, n, kValueHeads, kHidden);
    MultiplyHalf(l.beta, beta, n, kValueHeads, kHidden);
    Convolve<S><<<Blocks(n * kQkv, 256), 256>>>(
        wide, l.conv.floats(), mixed, n, isolated ? starts : nullptr, context);
    UnitVectors<S><<<n * 2 * kKeyHeads, kDim>>>(mixed);
    DeltaRates<S><<<Blocks(n * kValueHeads, 256), 256>>>(
        alpha, beta, l.a.floats(), l.dt.floats(), n * kValueHeads);
    if (isolated) {
      // The context from an empty memory, then every question from the
      // context's memory, kept in FP32.
      DeltaMemory<S><<<dim3(kValueHeads, 1), 256>>>(mixed, alpha, beta, q, 0,
                                                    spans, nullptr, memory);
      DeltaMemory<S><<<dim3(kValueHeads, questions), 256>>>(
          mixed, alpha, beta, q, 0, spans + 2, memory, nullptr);
    } else {
      DeltaMemory<S><<<kValueHeads, 256>>>(mixed, alpha, beta, q,
                                           static_cast<int>(n), nullptr,
                                           nullptr, nullptr);
    }
    // 16-bit input, as every other multiply: gufo's 8-bit (Q8_1) input here
    // put more numbers over 0.02 from Perplexity's and was no faster.
    HalfNormGate(q, l.norm.floats(), gate_values, input, n, kValueHeads, kDim);
    MultiplyHalf(l.out, y, n, kHidden, kInner);
  }

  template<class S>
  void Feedforward(const Layer& l, std::size_t n) {
    constexpr std::size_t kHidden = S::kHidden, kFfn = S::kFfn;
    Multiply(l.ffn_gate, input, ffn_gate, n, kFfn, kHidden);
    Multiply(l.ffn_up, input, ffn_up, n, kFfn, kHidden, ffn_gate);
    Multiply(l.ffn_down, ffn_up, y, n, kHidden, kFfn);
  }

  // Sets the isolated layout for a pass: ends holds the context's end, then
  // each question's end. Fewer than two ends turns it off.
  void Isolate(std::span<const std::uint32_t> ends, std::size_t n) {
    isolated = ends.size() >= 2;
    if (!isolated)
      return;
    if (ends.back() != n || ends[0] == 0)
      throw std::invalid_argument("question ends do not match the prompt");
    for (std::size_t i = 1; i < ends.size(); ++i)
      if (ends[i] <= ends[i - 1])
        throw std::invalid_argument("a question is empty");
    context = ends[0];
    questions = ends.size() - 1;
    std::vector<int> segment(n, -1), start(n, 0);
    std::vector<int> span{0, static_cast<int>(context)};
    std::vector<std::int32_t> position(n * 3);
    const auto& layout = images.layout();
    for (std::size_t t = 0; t < context; ++t) {
      const auto p = layout.images.empty()
                         ? std::array<std::int32_t, 3>{static_cast<int>(t),
                                                       static_cast<int>(t),
                                                       static_cast<int>(t)}
                         : layout.Position(static_cast<std::uint32_t>(t));
      std::copy(p.begin(), p.end(), position.begin() + (t * 3));
    }
    // Every question is numbered as if it came right after the context.
    for (std::size_t qi = 0; qi < questions; ++qi) {
      span.push_back(static_cast<int>(ends[qi]));
      span.push_back(static_cast<int>(ends[qi + 1] - ends[qi]));
      for (std::size_t t = ends[qi]; t < ends[qi + 1]; ++t) {
        segment[t] = static_cast<int>(qi);
        start[t] = static_cast<int>(ends[qi]);
        for (std::size_t axis = 0; axis < 3; ++axis)
          position[(t * 3) + axis] = position[((context - 1) * 3) + axis] + 1 +
                                     static_cast<std::int32_t>(t - ends[qi]);
      }
    }
    HIP_CHECK(hipMemcpy(segments, segment.data(), n * sizeof(int),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(starts, start.data(), n * sizeof(int),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(spans, span.data(), span.size() * sizeof(int),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(positions, position.data(),
                        position.size() * sizeof(std::int32_t),
                        hipMemcpyHostToDevice));
    const gufo::models::qwen::vision::DeviceRope table{
        positions, static_cast<std::uint32_t>(n), 0};
    HIP_CHECK(hipMemcpy(rope, &table, sizeof(table), hipMemcpyHostToDevice));
  }

  // Runs every layer; the last hidden state is then x + y.
  void Forward(std::span<const std::uint32_t> prompt,
               std::span<const std::uint32_t> ends, bool adapter) {
    if (s.hidden == Shape27B::kHidden)
      ForwardAs<Shape27B>(prompt, ends, adapter);
    else
      ForwardAs<ShapeFlash>(prompt, ends, adapter);
  }
  template<class S>
  void ForwardAs(std::span<const std::uint32_t> prompt,
                 std::span<const std::uint32_t> ends, bool adapter) {
    constexpr std::size_t kLayers = S::kLayers, kHidden = S::kHidden;
    const std::size_t n = prompt.size();
    if (n == 0 || n > capacity)
      throw std::invalid_argument("the prompt does not fit");
    if (adapter && !lora_mid)
      throw std::logic_error("no locate adapter is loaded");
    Isolate(ends, n);
    adapted = adapter;
    HIP_CHECK(hipMemcpy(ids, prompt.data(), n * 4, hipMemcpyHostToDevice));
    gufo::hip::LaunchBatchedEmbeddingLookup(embedding.data, embedding.type, ids,
                                            x, n, kHidden);
    if (adapted)
      SetRows<S>
          <<<Blocks(n * kHidden, 256), 256>>>(x, ids, marker, marker_row, n);
    images.Inject(x, 0, static_cast<std::uint32_t>(n), kHidden, 1, nullptr);
    const float* add = nullptr;  // the layer before's result, not yet in x
    for (std::size_t i = 0; i < kLayers; ++i) {
      const Layer& l = layers[i];
      HalfAddNorm(x, add, l.attn_norm.floats(), input, n, kHidden, kEps);
      i % 4 == 3 ? Attention<S>(l, n) : Recurrent<S>(l, n);
      HalfAddNorm(x, y, l.ffn_norm.floats(), input, n, kHidden, kEps);
      Feedforward<S>(l, n);
      add = y;
    }
    isolated = false;
    adapted = false;
    // A kernel that failed to start leaves old numbers behind: stop here.
    HIP_CHECK(hipGetLastError());
  }

  // Row r of the last hidden state after the final norm, on the CPU.
  std::vector<float> Normed(std::size_t r) const {
    const std::size_t hidden = s.hidden;
    std::vector<float> row(hidden);
    std::vector<float> rest(hidden);
    const std::size_t at = r * hidden;
    HIP_CHECK(hipMemcpy(row.data(), x + at, hidden * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(
        hipMemcpy(rest.data(), y + at, hidden * 4, hipMemcpyDeviceToHost));
    double sum = 0.0;
    for (std::size_t i = 0; i < hidden; ++i) {
      row[i] += rest[i];
      sum += double{row[i]} * row[i];
    }
    const float scale =
        1.0F / std::sqrt(static_cast<float>(sum / hidden) + kEps);
    for (std::size_t i = 0; i < hidden; ++i)
      row[i] = row[i] * scale * output_norm[i];
    return row;
  }

  // The listed rows after the final norm, Width() numbers each; with
  // `project`, the span head's outputs for each instead. Reuses ids for the
  // row list and ffn_gate for the result: both are free after a pass.
  std::vector<float> NormedRows(std::span<const std::size_t> rows,
                                bool project) {
    const std::size_t width = project ? head_width : s.hidden;
    std::vector<float> out(rows.size() * width);
    if (rows.empty())
      return out;
    std::vector<std::uint32_t> list(rows.size());
    std::ranges::transform(rows, list.begin(), [](std::size_t r) {
      return static_cast<std::uint32_t>(r);
    });
    HIP_CHECK(
        hipMemcpy(ids, list.data(), list.size() * 4, hipMemcpyHostToDevice));
    NormRows<<<list.size(), 256, s.hidden * 4>>>(
        x, y, ids, final_norm, project ? head : nullptr, ffn_gate,
        static_cast<unsigned>(s.hidden), static_cast<unsigned>(width));
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(out.data(), ffn_gate, out.size() * 4,
                        hipMemcpyDeviceToHost));
    return out;
  }

  // The model's score for each wanted token at row r.
  std::vector<float> ScoresAt(std::size_t r,
                              std::span<const std::uint32_t> wanted) const {
    const std::size_t hidden = s.hidden;
    const auto row = Normed(r);
    std::vector<float> out;
    for (const std::uint32_t token : wanted) {
      const std::uint16_t* w = output + (std::size_t{token} * hidden);
      float score = 0.0F;
      for (std::size_t i = 0; i < hidden; ++i)
        score += row[i] * FromBf16(w[i]);
      out.push_back(score);
    }
    return out;
  }
};

Engine::Engine(std::shared_ptr<const gufo::core::GgufReader> reader,
               std::shared_ptr<const vision_copy::PictureEncoder> encoder,
               std::size_t max_tokens)
    : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.reader = std::move(reader);
  m.encoder = std::move(encoder);
  m.capacity = (max_tokens + 255) / 256 * 256;  // gufo works in tiles
  const auto width = m.reader->GetMetadataUint64("qwen35.embedding_length");
  if (width == Shape27B::kHidden)
    m.s = SizesOf<Shape27B>();
  else if (width == ShapeFlash::kHidden)
    m.s = SizesOf<ShapeFlash>();
  else
    throw std::runtime_error(
        "not pplx-decider-v1.3 or pplx-decider-flash-v1.3");
  // The layer pattern the code assumes: attention every fourth layer.
  if (m.reader->GetMetadataUint64("qwen35.block_count") != m.s.layers ||
      m.reader->GetMetadataUint64("qwen35.feed_forward_length") != m.s.ffn ||
      m.reader->GetMetadataUint64("qwen35.attention.head_count") != m.s.heads ||
      m.reader->GetMetadataUint64("qwen35.ssm.time_step_rank") !=
          m.s.value_heads ||
      m.reader->GetMetadataUint64("qwen35.full_attention_interval") != 4)
    throw std::runtime_error("the model's sizes do not match its width");
  m.layers.resize(m.s.layers);
  std::string error;
  m.upload =
      gufo::hip::WeightUpload::Create(m.reader->GetMappedRegions(), &error);
  if (!m.upload)
    throw std::runtime_error(error);
  const auto* found = m.reader->FindTensor("output.weight");
  if (!found || found->type != gufo::core::GgmlType::kBF16 ||
      found->ElementCount() % m.s.hidden != 0)
    throw std::runtime_error("output.weight must be a BF16 table, " +
                             std::to_string(m.s.hidden) + " wide");
  const auto& output = *found;
  m.output = static_cast<const std::uint16_t*>(output.data);
  const auto& output_norm = m.Find("output_norm.weight", m.s.hidden);
  if (output_norm.type != gufo::core::GgmlType::kF32)
    throw std::runtime_error("not float32: output_norm.weight");
  m.output_norm = static_cast<const float*>(output_norm.data);
  m.embedding =
      m.Load("token_embd.weight", output.ElementCount(), Impl::Use::kTable);
  for (std::size_t i = 0; i < m.s.layers; ++i)
    m.LoadLayer(i);
  if (!m.upload->Finish(&error))
    throw std::runtime_error(error);
  m.ids = static_cast<std::uint32_t*>(m.Allocate(m.capacity * 4));
  m.x = m.Buffer(m.s.hidden);
  m.y = m.Buffer(m.s.hidden);
  // Layers run one at a time on one stream, and nothing outside a layer
  // reads these: the attention or recurrent buffers and the feedforward's
  // share one allocation. After a pass only NormedRows uses it (ffn_gate).
  {
    const std::size_t c = m.capacity, kv = kKvHeads * kHeadDim;
    std::size_t mixer = 0, feed = 0;
    const auto place = [](std::size_t& end, std::size_t bytes) {
      const std::size_t at = end;
      end += (bytes + 255) / 256 * 256;
      return at;
    };
    const std::size_t q = place(mixer, c * m.s.attention * 4),
                      k = place(mixer, c * kv * 4), v = place(mixer, c * kv * 4),
                      gate_values = place(mixer, c * m.s.attention * 4),
                      wide = place(mixer, c * 2 * m.s.attention * 4),
                      mixed = place(mixer, c * m.s.qkv * 4),
                      alpha = place(mixer, c * m.s.value_heads * 4),
                      beta = place(mixer, c * m.s.value_heads * 4),
                      packed = place(mixer, c * 2 * kv * 2),
                      ffn_gate = place(feed, c * m.s.ffn * 4),
                      ffn_up = place(feed, c * m.s.ffn * 2);
    auto* shared = static_cast<char*>(m.Allocate(std::max(mixer, feed)));
    m.q = reinterpret_cast<float*>(shared + q);
    m.k = reinterpret_cast<float*>(shared + k);
    m.v = reinterpret_cast<float*>(shared + v);
    m.gate_values = reinterpret_cast<float*>(shared + gate_values);
    m.wide = reinterpret_cast<float*>(shared + wide);
    m.mixed = reinterpret_cast<float*>(shared + mixed);
    m.alpha = reinterpret_cast<float*>(shared + alpha);
    m.beta = reinterpret_cast<float*>(shared + beta);
    m.packed = reinterpret_cast<_Float16*>(shared + packed);
    m.ffn_gate = reinterpret_cast<float*>(shared + ffn_gate);
    m.ffn_up = reinterpret_cast<_Float16*>(shared + ffn_up);
  }
  // Widest input: the attention gate's output or the recurrent output's.
  m.input = m.Allocate(m.capacity * std::max(m.s.attention, m.s.inner) *
                       sizeof(_Float16));
  m.segments = static_cast<int*>(m.Allocate(m.capacity * sizeof(int)));
  m.starts = static_cast<int*>(m.Allocate(m.capacity * sizeof(int)));
  m.spans = static_cast<int*>(m.Allocate((m.capacity + 1) * 2 * sizeof(int)));
  m.memory = static_cast<float*>(
      m.Allocate(m.s.value_heads * kDim * kDim * sizeof(float)));
  m.positions = static_cast<std::int32_t*>(
      m.Allocate(m.capacity * 3 * sizeof(std::int32_t)));
  m.rope = static_cast<gufo::models::qwen::vision::DeviceRope*>(
      m.Allocate(sizeof(gufo::models::qwen::vision::DeviceRope)));
}

Engine::~Engine() = default;

void Engine::SetImages(
    std::shared_ptr<const gufo::models::qwen::vision::Prompt> images) {
  impl_->images.Configure(std::move(images), impl_->encoder, nullptr);
}

std::vector<float> Engine::Scores(std::span<const std::uint32_t> prompt,
                                  std::span<const std::uint32_t> wanted) {
  impl_->Forward(prompt, {}, false);
  return impl_->ScoresAt(prompt.size() - 1, wanted);
}

std::vector<std::vector<float>> Engine::IsolatedScores(
    std::span<const std::uint32_t> prompt, std::span<const std::uint32_t> ends,
    std::span<const std::uint32_t> wanted) {
  impl_->Forward(prompt, ends, false);
  std::vector<std::vector<float>> out;
  for (const std::uint32_t end : ends.subspan(1))
    out.push_back(impl_->ScoresAt(end - 1, wanted));
  return out;
}

std::size_t Engine::Width() const {
  return impl_->s.hidden;
}
std::size_t Engine::Layers() const {
  return impl_->s.layers;
}
std::size_t Engine::ValuesPerKey() const {
  return impl_->s.value_heads / kKeyHeads;
}

LocateRows Engine::Locate(std::span<const std::uint32_t> prompt,
                          std::span<const std::uint32_t> ends,
                          std::span<const std::size_t> document,
                          std::span<const std::size_t> markers) {
  Impl& m = *impl_;
  if (!m.head)
    throw std::logic_error("SetLocateHead before Locate");
  for (const auto rows : {document, markers})
    if (std::ranges::any_of(rows, [&](auto r) { return r >= prompt.size(); }))
      throw std::out_of_range("no such row");
  m.Forward(prompt, ends, true);
  return {.projections = m.NormedRows(document, true),
          .markers = m.NormedRows(markers, false)};
}

void Engine::SetLocateHead(std::span<const float> weight,
                           std::span<const float> bias) {
  Impl& m = *impl_;
  if (bias.empty() || weight.size() != m.s.hidden * bias.size())
    throw std::runtime_error("the span head does not match the model");
  std::vector<float> head(weight.begin(), weight.end());
  head.insert(head.end(), bias.begin(), bias.end());
  m.head = static_cast<float*>(m.Allocate(head.size() * 4));
  HIP_CHECK(
      hipMemcpy(m.head, head.data(), head.size() * 4, hipMemcpyHostToDevice));
  m.final_norm = static_cast<float*>(m.Allocate(m.s.hidden * 4));
  HIP_CHECK(hipMemcpy(m.final_norm, m.output_norm, m.s.hidden * 4,
                      hipMemcpyHostToDevice));
  m.head_width = bias.size();
}

void Engine::AddLora(const std::string& tensor, std::span<const float> a,
                     std::span<const float> b, std::size_t rank) {
  Impl& m = *impl_;
  const auto found = m.by_name.find(tensor);
  if (found == m.by_name.end())
    throw std::runtime_error("the adapter changes an unknown weight: " +
                             tensor);
  const auto* info = m.reader->FindTensor(tensor);
  const std::size_t in = info->dimensions.at(0);
  const std::size_t out = info->dimensions.at(1);
  if (rank != kRank || a.size() != kRank * in || b.size() != out * kRank)
    throw std::runtime_error("the adapter's shape does not match " + tensor);
  Lora& lora = found->second->lora;
  if (lora.a)
    throw std::runtime_error("the adapter changes a weight twice: " + tensor);
  const auto upload = [&](std::span<const float> values) {
    std::vector<std::uint16_t> half(values.size());
    std::ranges::transform(values, half.begin(), ToBf16);
    void* p = m.Allocate(half.size() * 2);
    HIP_CHECK(
        hipMemcpy(p, half.data(), half.size() * 2, hipMemcpyHostToDevice));
    return p;
  };
  lora.a = upload(a);
  lora.b = upload(b);
  if (!m.lora_mid) {
    m.lora_mid = m.Buffer(kRank);
    m.lora_half = static_cast<_Float16*>(
        m.Allocate(m.capacity * kRank * sizeof(_Float16)));
  }
}

void Engine::SetLocateEmbedding(std::uint32_t token,
                                std::span<const float> row) {
  Impl& m = *impl_;
  const std::size_t hidden = m.s.hidden;
  if (row.size() != hidden ||
      std::size_t{token} >=
          m.reader->FindTensor("token_embd.weight")->ElementCount() / hidden)
    throw std::runtime_error("the locate marker does not fit the model");
  m.marker = token;
  if (!m.marker_row)
    m.marker_row = static_cast<float*>(m.Allocate(hidden * sizeof(float)));
  HIP_CHECK(hipMemcpy(m.marker_row, row.data(), hidden * sizeof(float),
                      hipMemcpyHostToDevice));
}

}  // namespace gufo::models::pplx_decider
