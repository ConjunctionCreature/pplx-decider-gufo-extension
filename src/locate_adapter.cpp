#include "locate_adapter.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gufo::models::pplx_decider {
namespace {

constexpr std::string_view kPrefix = "language_model.layers.";
constexpr std::string_view kDown = ".lora_a";
constexpr std::string_view kUp = ".lora_b";
// The engine's LoRA kernels run at this rank only.
constexpr std::size_t kRank = 64;

// What the GGUF calls a module, and where its value heads were reordered.
enum class Heads { kNone, kUp, kUpAfterKeys, kDown };
struct Module {
  std::string_view name;
  std::string_view tensor;
  Heads heads;
};
constexpr std::array kTensors = {
    Module{"self_attn.q_proj", "attn_q", Heads::kNone},
    Module{"self_attn.k_proj", "attn_k", Heads::kNone},
    Module{"self_attn.v_proj", "attn_v", Heads::kNone},
    Module{"self_attn.o_proj", "attn_output", Heads::kNone},
    Module{"linear_attn.in_proj_qkv", "attn_qkv", Heads::kUpAfterKeys},
    Module{"linear_attn.in_proj_z", "attn_gate", Heads::kUp},
    Module{"linear_attn.in_proj_a", "ssm_alpha", Heads::kUp},
    Module{"linear_attn.in_proj_b", "ssm_beta", Heads::kUp},
    Module{"linear_attn.out_proj", "ssm_out", Heads::kDown},
    Module{"mlp.gate_proj", "ffn_gate", Heads::kNone},
    Module{"mlp.up_proj", "ffn_up", Heads::kNone},
    Module{"mlp.down_proj", "ffn_down", Heads::kNone},
};
// Queries and keys come before the values in in_proj_qkv: 2 * 16 heads * 128.
constexpr std::size_t kKeyRows = 2 * kKeyHeads * kRecurrentHeadDim;

}  // namespace

LocateAdapter::LocateAdapter(Engine& engine,
                             const std::filesystem::path& folder) {
  std::ifstream file(folder / "locate_config.json");
  std::stringstream text;
  text << file.rdbuf();
  if (!file)
    throw std::runtime_error("cannot read " +
                             (folder / "locate_config.json").string());
  const auto config = gufo::json::parse(text.str());
  const auto* lora = config.find("lora");
  const auto* head = config.find("head");
  const auto* marker = config.find("marker_id");
  const auto number = [](const gufo::json::Value* object, const char* key) {
    const auto* value = object ? object->find(key) : nullptr;
    return value && value->is_number() ? value->as_double() : -1.0;
  };
  const double rank = number(lora, "rank");
  // The values this code was written for.
  if (config.member_str("format") != "pplx-decider-locate-span-v1" ||
      rank != kRank || number(lora, "alpha") != rank ||
      number(lora, "layers") != 0 ||
      number(head, "width") != SpanHead::kWidth ||
      number(head, "max_span") != SpanHead::kMaxSpan ||
      number(head, "proposals") != SpanHead::kProposals ||
      number(config.find("thresholds"), "default") != SpanHead::kCutoff ||
      !marker || !marker->is_number() || marker->as_double() < 0 ||
      marker->as_double() >= 4294967296.0 ||
      marker->as_double() !=
          static_cast<double>(static_cast<std::uint32_t>(marker->as_double())))
    throw std::runtime_error("not a known locate-span adapter");
  marker_ = static_cast<std::uint32_t>(marker->as_double());

  TensorFile heads(folder / "head.safetensors");
  head_.emplace(heads, engine.Width());
  engine.SetLocateHead(head_->TokenWeight(), head_->TokenBias());

  TensorFile weights(folder / "adapter.safetensors");
  engine.SetLocateEmbedding(
      marker_,
      weights.Read("language_model.embed_tokens.locate", {engine.Width()}));
  const std::size_t per_key = engine.ValuesPerKey();
  std::size_t added = 0;
  for (const auto& down : weights.header().tensors) {
    std::string_view name = down.name;
    if (!name.starts_with(kPrefix) || !name.ends_with(kDown))
      continue;
    name.remove_prefix(kPrefix.size());
    name.remove_suffix(kDown.size());
    const std::size_t dot = name.find('.');
    const std::string_view layer = name.substr(0, dot);
    const std::string_view module =
        dot == std::string_view::npos ? "" : name.substr(dot + 1);
    const auto* known = std::ranges::find(kTensors, module, &Module::name);
    if (known == kTensors.end() || down.shape.size() != 2)
      throw std::runtime_error("unexpected tensor " + down.name);
    const std::string other =
        down.name.substr(0, down.name.size() - kDown.size()) + std::string(kUp);
    const auto up = std::ranges::find(weights.header().tensors, other,
                                      &gufo::safetensors::Tensor::name);
    if (up == weights.header().tensors.end())
      throw std::runtime_error("no tensor " + other);
    // A is [rank][in] and B is [out][rank]; a zero size would divide by zero
    // in the reorders below.
    if (down.shape[0] != kRank || down.shape[1] == 0 || up->shape.size() != 2 ||
        up->shape[0] == 0 || up->shape[1] != kRank)
      throw std::runtime_error("unexpected shape for " + down.name);
    auto a = weights.Read(down);
    auto b = weights.Read(*up);
    if (known->heads == Heads::kUp)
      b = ReorderRows(b, static_cast<std::size_t>(rank), 0, per_key);
    else if (known->heads == Heads::kUpAfterKeys)
      b = ReorderRows(b, static_cast<std::size_t>(rank), kKeyRows, per_key);
    else if (known->heads == Heads::kDown)
      a = ReorderColumns(a, down.shape[1], per_key);
    engine.AddLora("blk." + std::string(layer) + "." +
                       std::string(known->tensor) + ".weight",
                   a, b, static_cast<std::size_t>(rank));
    ++added;
  }
  // Seven modules in each attention layer (every fourth), eight in each
  // recurrent one: 496 for the 27B, 248 for Flash. Two tensors per module,
  // and the marker.
  const std::size_t modules =
      engine.Layers() / 4 * 7 + engine.Layers() / 4 * 3 * 8;
  if (added != modules || weights.header().tensors.size() != 2 * modules + 1)
    throw std::runtime_error("the adapter does not match the model");
}

}  // namespace gufo::models::pplx_decider
