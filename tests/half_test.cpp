// GPU tests for the 16-bit kernels (src/half.hip). No model: random Q8_0
// weights and FP16 inputs. Needs the GPU; seconds.
//
// HalfMultiplyPair: the feedforward's gate and up in one pass gives the same
// bits as HalfMultiply's FP32 gate followed by its SwiGLU up, at tile edges.
// HalfMultiplyGroup: several weights in one launch give the same bits as one
// HalfMultiply each, with parts that end mid-tile.

#include "src/half.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace gufo::models::pplx_decider;
using gufo::core::GgmlType;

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

void* Upload(const void* data, std::size_t bytes) {
  void* p = nullptr;
  HIP(hipMalloc(&p, bytes));
  HIP(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice));
  return p;
}

// m rows of k Q8_0 values: per 32, an FP16 scale then 32 int8.
std::vector<std::uint8_t> RandomQ8(std::size_t m, std::size_t k,
                                   std::mt19937& rng) {
  std::uniform_int_distribution<int> q(-127, 127);
  std::uniform_real_distribution<float> d(0.001F, 0.02F);
  std::vector<std::uint8_t> w(m * k / 32 * 34);
  for (std::size_t b = 0; b < w.size(); b += 34) {
    const _Float16 scale = static_cast<_Float16>(d(rng));
    std::memcpy(&w[b], &scale, 2);
    for (int i = 0; i < 32; ++i)
      w[b + 2 + i] =
          static_cast<std::uint8_t>(static_cast<std::int8_t>(q(rng)));
  }
  return w;
}

// m rows of k BF16 values.
std::vector<std::uint8_t> RandomBF16(std::size_t m, std::size_t k,
                                     std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0F, 0.02F);
  std::vector<std::uint8_t> w(m * k * 2);
  for (std::size_t i = 0; i < m * k; ++i) {
    const float f = normal(rng);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const auto top = static_cast<std::uint16_t>(bits >> 16);
    std::memcpy(&w[i * 2], &top, 2);
  }
  return w;
}

std::vector<std::uint8_t> RandomWeights(GgmlType type, std::size_t m,
                                        std::size_t k, std::mt19937& rng) {
  return type == GgmlType::kBF16 ? RandomBF16(m, k, rng) : RandomQ8(m, k, rng);
}

std::string Name(GgmlType type) {
  return type == GgmlType::kBF16 ? "BF16" : "Q8_0";
}

void TestPair(GgmlType type, std::size_t batch, std::size_t m, std::size_t k) {
  std::mt19937 rng(static_cast<unsigned>(batch * 1009 + m * 31 + k));
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto gate_w = RandomWeights(type, m, k, rng),
             up_w = RandomWeights(type, m, k, rng);
  std::vector<_Float16> x(batch * k);
  for (auto& v : x)
    v = static_cast<_Float16>(normal(rng));
  void* dg = Upload(gate_w.data(), gate_w.size());
  void* du = Upload(up_w.data(), up_w.size());
  void* dx = Upload(x.data(), x.size() * 2);
  void *gate = nullptr, *want = nullptr, *got = nullptr;
  HIP(hipMalloc(&gate, batch * m * 4));
  HIP(hipMalloc(&want, batch * m * 2));
  HIP(hipMalloc(&got, batch * m * 2));
  HalfMultiply(type, dg, dx, gate, batch, m, k);
  HalfMultiply(type, du, dx, want, batch, m, k,
               static_cast<const float*>(gate));
  HalfMultiplyPair(type, dg, du, dx, got, batch, m, k);
  HIP(hipDeviceSynchronize());
  std::vector<std::uint16_t> a(batch * m), b(batch * m);
  HIP(hipMemcpy(a.data(), want, a.size() * 2, hipMemcpyDeviceToHost));
  HIP(hipMemcpy(b.data(), got, b.size() * 2, hipMemcpyDeviceToHost));
  std::size_t differ = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    differ += a[i] != b[i];
  Expect(differ == 0,
         "gate and up in one pass give the two-call answer bit for bit, " +
             Name(type) + ", batch " + std::to_string(batch) + ", " +
             std::to_string(m) + " x " + std::to_string(k),
         std::to_string(differ) + " of " + std::to_string(a.size()) +
             " values differ");
  for (void* p : {dg, du, dx, gate, want, got})
    (void)hipFree(p);
}

// One HalfMultiplyGroup over parts of these row counts, against one
// HalfMultiply each.
void TestGroup(GgmlType type, std::size_t batch,
               const std::vector<std::size_t>& ms, std::size_t k) {
  std::mt19937 rng(static_cast<unsigned>(batch * 7919 + ms[0] * 13 + k));
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<_Float16> x(batch * k);
  for (auto& v : x)
    v = static_cast<_Float16>(normal(rng));
  void* dx = Upload(x.data(), x.size() * 2);
  std::vector<HalfPart> parts;
  std::vector<void*> want, owned{dx};
  std::size_t total = 0;
  std::string shape;
  for (std::size_t m : ms) {
    const auto w = RandomWeights(type, m, k, rng);
    void* dw = Upload(w.data(), w.size());
    void *a = nullptr, *b = nullptr;
    HIP(hipMalloc(&a, batch * m * 4));
    HIP(hipMalloc(&b, batch * m * 4));
    HalfMultiply(type, dw, dx, a, batch, m, k);
    parts.push_back({dw, static_cast<float*>(b), m});
    want.push_back(a);
    owned.insert(owned.end(), {dw, a, b});
    total += batch * m;
    shape += (shape.empty() ? "" : " + ") + std::to_string(m);
  }
  HalfMultiplyGroup(type, parts.data(), parts.size(), dx, batch, k);
  HIP(hipDeviceSynchronize());
  std::size_t differ = 0;
  for (std::size_t i = 0; i < ms.size(); ++i) {
    std::vector<std::uint32_t> a(batch * ms[i]), b(batch * ms[i]);
    HIP(hipMemcpy(a.data(), want[i], a.size() * 4, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(b.data(), parts[i].y, b.size() * 4, hipMemcpyDeviceToHost));
    for (std::size_t j = 0; j < a.size(); ++j)
      differ += a[j] != b[j];
  }
  Expect(differ == 0,
         "weights multiplied in one launch give one multiply each bit for "
         "bit, " +
             Name(type) + ", batch " + std::to_string(batch) + ", " + shape +
             " rows x " + std::to_string(k),
         std::to_string(differ) + " of " + std::to_string(total) +
             " values differ");
  for (void* p : owned)
    (void)hipFree(p);
}

}  // namespace

int main() {
  // Batches at each tile-size edge (64, 128) and past one big tile; row
  // counts with more than 8 row tiles (the tile walk's group of 8), and some
  // not a multiple of 16.
  for (GgmlType type : {GgmlType::kQ8_0, GgmlType::kBF16}) {
    for (std::size_t batch : {1, 17, 64, 65, 128, 129, 257})
      for (std::size_t m : {128, 270, 1300})
        TestPair(type, batch, m, 1024);
    for (std::size_t batch : {1, 17, 64, 65, 128, 129, 257}) {
      TestGroup(type, batch, {512, 128, 128}, 1024);   // q, k, v
      TestGroup(type, batch, {2304, 256, 256}, 1024);  // over 8 row tiles
      TestGroup(type, batch, {272, 80, 200}, 1024);    // ends mid-tile
      TestGroup(type, batch, {32, 32}, 1024);          // alpha, beta
      TestGroup(type, batch, {48, 20}, 1024);
    }
  }
  std::printf("%d passed, %d failed\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
