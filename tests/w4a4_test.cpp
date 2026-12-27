// GPU tests for the int4 kernels (src/w4a4.hip), against exact CPU math. No
// model: random activations, weights and scales. Needs the GPU; seconds.
//
// W4RotateQuantize: the 1024-point rotation and 4-bit rounding, at both model
// widths, Flash's padded to 3072. W4Multiply: the int4 product at tile edges
// (batch 1, 17, 128, 129, 257), with and without the gate and the adapter.

#include "src/w4a4.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace gufo::models::pplx_decider;

int g_passed = 0;
int g_failed = 0;

void Expect(bool ok, const std::string& promise, const std::string& detail) {
  ++(ok ? g_passed : g_failed);
  std::printf("%s  %s (%s)\n", ok ? "pass" : "FAIL", promise.c_str(),
              detail.c_str());
}

void Hip(hipError_t e, int line) {
  if (e != hipSuccess) {
    std::printf("FAIL  HIP error %s at line %d\n", hipGetErrorString(e), line);
    std::exit(1);
  }
}
#define HIP(x) Hip((x), __LINE__)

// Device buffer holding a copy of a host vector (or n zero bytes).
struct Device {
  void* p = nullptr;
  explicit Device(std::size_t bytes) {
    HIP(hipMalloc(&p, std::max<std::size_t>(bytes, 1)));
  }
  template<class T>
  explicit Device(const std::vector<T>& v) : Device(v.size() * sizeof(T)) {
    HIP(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  template<class T>
  std::vector<T> Read(std::size_t n) const {
    std::vector<T> v(n);
    HIP(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

std::string Fmt(const char* f, double a, double b) {
  char buf[96];
  std::snprintf(buf, sizeof buf, f, a, b);
  return buf;
}

void CpuRotate(
    std::vector<double>& v) {  // normalized 1024-point Walsh-Hadamard
  for (std::size_t len = 1; len < kW4Block; len <<= 1)
    for (std::size_t i = 0; i < kW4Block; i += len * 2)
      for (std::size_t j = i; j < i + len; ++j) {
        const double a = v[j], b = v[j + len];
        v[j] = a + b;
        v[j + len] = a - b;
      }
  for (double& x : v)
    x /= 32.0;  // sqrt(1024)
}

int Nibble(const std::vector<std::uint8_t>& buf, std::size_t i) {
  const int v = (i & 1) ? (buf[i >> 1] >> 4) : (buf[i >> 1] & 0xF);
  return v >= 8 ? v - 16 : v;
}

float Bf16ToFloat(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void TestRotateQuantize(std::size_t k) {
  const std::size_t batch = 7, k_pad = W4PaddedK(k), blocks = k_pad / kW4Block;
  const float clip = 0.75F;
  std::mt19937 rng(42 + static_cast<unsigned>(k));
  std::normal_distribution<float> dist(0.0F, 1.5F);
  std::vector<_Float16> x(batch * k);
  for (auto& v : x)
    v = static_cast<_Float16>(dist(rng));
  for (std::size_t j = 1024; j < 2048; ++j)  // an all-zero block: scale floor
    x[3 * k + j] = static_cast<_Float16>(0.0F);
  x[5 * k + 17] = static_cast<_Float16>(80.0F);  // an outlier channel

  const Device dx(x), dq(batch * k_pad / 2), ds(batch * blocks * sizeof(float));
  W4RotateQuantize(dx.p, dq.p, static_cast<float*>(ds.p), batch, k, clip);
  HIP(hipDeviceSynchronize());
  const auto q = dq.Read<std::uint8_t>(batch * k_pad / 2);
  const auto s = ds.Read<float>(batch * blocks);

  double worst_scale = 0.0;
  int wrong = 0;
  for (std::size_t t = 0; t < batch; ++t)
    for (std::size_t b = 0; b < blocks; ++b) {
      std::vector<double> v(kW4Block, 0.0);  // past k: the zero padding
      for (std::size_t i = 0; i < kW4Block && b * kW4Block + i < k; ++i)
        v[i] = static_cast<float>(x[t * k + b * kW4Block + i]);
      CpuRotate(v);
      double amax = 0.0;
      for (double e : v)
        amax = std::max(amax, std::abs(e));
      const double want = std::max(amax, 1e-12) * clip / 7.0;
      const double got = s[t * blocks + b];
      worst_scale = std::isfinite(got)
                        ? std::max(worst_scale, std::abs(got - want) / want)
                        : INFINITY;
      for (std::size_t i = 0; i < kW4Block; ++i) {
        const double r = v[i] / want;
        const int ref = std::clamp(static_cast<int>(std::nearbyint(r)), -8, 7);
        const int diff =
            std::abs(Nibble(q, t * k_pad + b * kW4Block + i) - ref);
        // FP32 on the GPU may round a near-exact half the other way.
        const bool tie = std::abs(r - std::floor(r) - 0.5) <= 1e-3;
        wrong += diff > 1 || (diff == 1 && !tie);
      }
    }
  Expect(worst_scale < 1e-5 && wrong == 0,
         "W4RotateQuantize rotates and rounds width " + std::to_string(k) +
             " (padded to " + std::to_string(k_pad) +
             ") as exact CPU math does, ties aside",
         Fmt("worst scale error %.1e, %.0f wrong values", worst_scale, wrong));
}

void TestMultiply(std::size_t batch, std::size_t m, std::size_t k, bool gate,
                  bool adapter) {
  const std::size_t blocks = k / kW4Block, rank = 64,
                    rows = std::max<std::size_t>(batch, 1);
  std::mt19937 rng(static_cast<unsigned>(batch * 1009 + m * 31 + k + gate * 7 +
                                         adapter * 13));
  std::uniform_int_distribution<int> nib(0, 15);
  std::uniform_real_distribution<float> scale(0.01F, 0.2F);
  std::normal_distribution<float> normal(0.0F, 1.0F);

  std::vector<std::uint8_t> wq(m * k / 2), xq(rows * k / 2);
  for (auto& b : wq)
    b = static_cast<std::uint8_t>(nib(rng) | nib(rng) << 4);
  for (auto& b : xq)
    b = static_cast<std::uint8_t>(nib(rng) | nib(rng) << 4);
  std::vector<float> ws(m * blocks), xs(rows * blocks), g(rows * m);
  for (auto& v : ws)
    v = scale(rng);
  for (auto& v : xs)
    v = scale(rng);
  for (auto& v : g)
    v = normal(rng);
  std::vector<std::uint16_t> lb(m * rank);
  std::vector<_Float16> lx(rows * rank);
  for (auto& v : lb) {
    const float f = normal(rng) * 0.1F;
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    v = static_cast<std::uint16_t>(u >> 16);
  }
  for (auto& v : lx)
    v = static_cast<_Float16>(normal(rng) * 0.5F);

  const Device dwq(wq), dws(ws), dxq(xq), dxs(xs), dg(g), dlb(lb), dlx(lx),
      dy(rows * m * sizeof(float));
  W4Multiply(
      dwq.p, static_cast<float*>(dws.p), dxq.p, static_cast<float*>(dxs.p),
      dy.p, batch, m, k, gate ? static_cast<float*>(dg.p) : nullptr,
      adapter ? dlb.p : nullptr, adapter ? dlx.p : nullptr, adapter ? rank : 0);
  HIP(hipDeviceSynchronize());
  const std::string what =
      std::string("W4Multiply") + (gate && adapter ? " with gate and adapter"
                                   : gate          ? " with gate"
                                   : adapter       ? " with adapter"
                                                   : "");
  if (batch == 0) {
    Expect(hipGetLastError() == hipSuccess, what + " accepts an empty batch",
           "batch 0");
    return;
  }
  const auto y32 = dy.Read<float>(batch * m);
  const auto y16 = dy.Read<__half>(batch * m);

  // First, middle, last and tile-edge tokens and rows.
  std::vector<std::size_t> tokens = {0, batch - 1, batch / 2},
                           outs = {0, 1, 15, 16, 127, m - 1};
  for (std::size_t t : {1, 15, 16, 127, 128, 255, 256})
    if (t < batch)
      tokens.push_back(t);
  if (m > 128)
    outs.push_back(128);
  double worst = 0.0;
  for (std::size_t t : tokens)
    for (std::size_t r : outs) {
      double acc = 0.0;
      for (std::size_t b = 0; b < blocks; ++b) {
        std::int64_t sum = 0;
        for (std::size_t j = b * kW4Block; j < (b + 1) * kW4Block; ++j)
          sum += Nibble(wq, r * k + j) * Nibble(xq, t * k + j);
        acc +=
            static_cast<double>(sum) * ws[r * blocks + b] * xs[t * blocks + b];
      }
      for (std::size_t j = 0; adapter && j < rank;
           ++j)  // BF16 weights read as FP16
        acc += static_cast<float>(
                   static_cast<_Float16>(Bf16ToFloat(lb[r * rank + j]))) *
               static_cast<double>(static_cast<float>(lx[t * rank + j]));
      const double gv = g[t * m + r];
      const double want = gate ? gv / (1.0 + std::exp(-gv)) * acc : acc;
      const double got = gate
                             ? static_cast<double>(__half2float(y16[t * m + r]))
                             : y32[t * m + r];
      worst = std::max(worst,
                       std::abs(got - want) / std::max(std::abs(want), 1e-4));
    }
  const double tol = gate ? 2e-3 : 2e-5;  // the gated output is FP16
  Expect(worst < tol,
         what + " matches exact integer math, batch " + std::to_string(batch) +
             ", " + std::to_string(m) + " x " + std::to_string(k),
         Fmt("worst relative error %.1e, limit %.0e", worst, tol));
}

}  // namespace

int main() {
  for (std::size_t k : {2048, 2560, 5120})
    TestRotateQuantize(k);
  for (bool gate : {false, true})
    for (bool adapter : {false, true}) {
      TestMultiply(0, 128, 1024, gate, adapter);
      TestMultiply(1, 128, 1024, gate, adapter);
      TestMultiply(17, 256, 2048, gate, adapter);
      TestMultiply(128, 256, 2048, gate, adapter);
      TestMultiply(129, 256, 2048, gate, adapter);
      TestMultiply(257, 256, 5120, gate, adapter);
    }
  std::printf("%d passed, %d failed\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
