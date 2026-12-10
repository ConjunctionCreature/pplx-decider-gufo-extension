#include "locate.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

#include "protocol.hpp"

namespace gufo::models::pplx_decider {
namespace {

using gufo::json::Value;

constexpr std::size_t kMaxQuestions = 128;
constexpr std::size_t kMaxSpan = 128;
constexpr std::size_t kProposals = 128;
constexpr double kCutoff = 0.5;
constexpr std::size_t kKeyHeads = 16;

std::string NeutralizeLocate(std::string text) {
  constexpr std::string_view kWord = "<|locate|>";
  constexpr std::string_view kPlain = "\xef\xbc\x9c|locate|\xef\xbc\x9e";
  for (std::size_t at = 0; (at = text.find(kWord, at)) != std::string::npos;
       at += kPlain.size())
    text.replace(at, kWord.size(), kPlain);
  return Neutralize(std::move(text));
}

bool Continues(char byte) {
  return (static_cast<unsigned char>(byte) & 0xC0U) == 0x80U;
}

// Python's str.isspace for one UTF-8 character.
bool IsSpace(std::string_view c) {
  static const std::vector<std::string> kWide = {
      "\xc2\x85",     "\xc2\xa0",     "\xe1\x9a\x80", "\xe2\x80\xa8",
      "\xe2\x80\xa9", "\xe2\x80\xaf", "\xe2\x81\x9f", "\xe3\x80\x80"};
  if (c.size() == 1) {
    const char b = c[0];
    return (b >= 9 && b <= 13) || (b >= 28 && b <= 32);
  }
  // U+2000 to U+200A.
  if (c.size() == 3 && c.starts_with("\xe2\x80") &&
      static_cast<unsigned char>(c[2]) >= 0x80 &&
      static_cast<unsigned char>(c[2]) <= 0x8A)
    return true;
  return std::ranges::find(kWide, c) != kWide.end();
}

// Byte position of every character, and of the end.
std::vector<std::size_t> CharacterStarts(std::string_view text) {
  std::vector<std::size_t> out;
  for (std::size_t i = 0; i < text.size(); ++i)
    if (!Continues(text[i]))
      out.push_back(i);
  out.push_back(text.size());
  return out;
}

bool Blank(std::string_view text) {
  const auto starts = CharacterStarts(text);
  for (std::size_t i = 0; i + 1 < starts.size(); ++i)
    if (!IsSpace(text.substr(starts[i], starts[i + 1] - starts[i])))
      return false;
  return true;
}

std::size_t OldHead(std::size_t head, std::size_t per_key) {
  return head % kKeyHeads * per_key + head / kKeyHeads;
}

std::vector<std::size_t> Best(std::span<const float> scores) {
  std::vector<std::size_t> order(scores.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  const std::size_t count = std::min(kProposals, order.size());
  std::partial_sort(
      order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count),
      order.end(),
      [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
  order.resize(count);
  return order;
}

float Dot(const float* a, const float* b) {
  float sum = 0;
  for (std::size_t i = 0; i < SpanHead::kWidth; ++i)
    sum += a[i] * b[i];
  return sum;
}

}  // namespace

bool IsLocate(const Value& question) {
  return question.is_object() && question.member_str("type") == "locate";
}

Value WithoutLocate(const Value& request) {
  Value questions = Value::object();
  for (const auto& [name, question] : request.find("questions")->members())
    if (!IsLocate(question))
      questions[name] = question;
  Value out = request;
  out["questions"] = questions;
  return out;
}

LocateRequest ParseLocate(const Value& request) {
  const Value* state = request.find("state");
  if (!ImageUrls(request).empty() || !state || !state->is_string() ||
      request.find("questions")->size() > kMaxQuestions)
    throw std::invalid_argument(
        "Locate requires text state, no images, and at most 128 questions");
  LocateRequest out;
  out.state = state->str();
  if (out.state.empty())
    throw std::invalid_argument("Locate state must contain text");
  for (const auto& [name, question] : request.find("questions")->members()) {
    if (!IsLocate(question))
      continue;
    if (name.empty())
      throw std::invalid_argument("Question IDs must be nonempty strings");
    const Value* text = question.find("instructions");
    if (text && !text->is_null() && !text->is_string())
      throw std::invalid_argument("Question " + Quote(name) +
                                  ": Locate instructions must be text or "
                                  "null");
    const bool given = text && text->is_string() && !Blank(text->str());
    out.names.push_back(name);
    out.texts.push_back("Question:\nLocate verbatim spans:\n" +
                        NeutralizeLocate(given ? text->str() : name));
  }
  const std::string escaped = NeutralizeLocate(out.state);
  out.context = ContextOpening() + "State:\n" + escaped;
  out.begin =
      CharacterStarts(out.context).size() - CharacterStarts(escaped).size();
  return out;
}

std::vector<CharRange> TokenRanges(std::string_view text,
                                   std::span<const std::string> pieces) {
  const auto starts = CharacterStarts(text);
  // The character that byte b is part of.
  const auto character = [&](std::size_t b) {
    return static_cast<std::size_t>(std::ranges::upper_bound(starts, b) -
                                    starts.begin()) -
           1;
  };
  std::vector<CharRange> out;
  std::size_t at = 0;
  for (const std::string& piece : pieces) {
    if (text.substr(at, piece.size()) != piece)
      throw std::invalid_argument(
          "locate cannot map the tokens to the state; is it NFC text?");
    if (piece.empty()) {
      out.emplace_back(0, 0);
      continue;
    }
    out.emplace_back(character(at), character(at + piece.size() - 1) + 1);
    at += piece.size();
  }
  if (at != text.size())
    throw std::invalid_argument(
        "locate cannot map the tokens to the state; is it NFC text?");
  return out;
}

Value LocateAnswer(std::string_view state, std::span<const CharRange> offsets,
                   std::span<const TokenSpan> spans) {
  const auto starts = CharacterStarts(state);
  const auto space = [&](std::size_t i) {
    return IsSpace(state.substr(starts[i], starts[i + 1] - starts[i]));
  };
  std::map<CharRange, double> unique;
  for (const TokenSpan& span : spans) {
    std::size_t a = offsets[span.first].first;
    std::size_t b = offsets[span.last].second;
    while (a < b && space(a))
      ++a;
    while (b > a && space(b - 1))
      --b;
    if (a < b) {
      double& score = unique[{a, b}];
      score = std::max(score, span.score);
    }
  }
  Value list = Value::array();
  for (const auto& [range, score] : unique) {
    const auto [a, b] = range;
    Value item = Value::object();
    item["start"] = static_cast<double>(a);
    item["end"] = static_cast<double>(b);
    item["text"] = std::string(state.substr(starts[a], starts[b] - starts[a]));
    item["score"] = score;
    list.push_back(item);
  }
  Value out = Value::object();
  out["type"] = "locate";
  out["spans"] = list;
  return out;
}

TensorFile::TensorFile(const std::filesystem::path& path)
    : file_(path, std::ios::binary) {
  if (!file_)
    throw std::runtime_error("cannot read " + path.string());
  const auto size = std::filesystem::file_size(path);
  std::array<std::byte, gufo::safetensors::kLengthBytes> prefix{};
  file_.read(reinterpret_cast<char*>(prefix.data()), prefix.size());
  std::vector<std::byte> header(gufo::safetensors::HeaderLength(prefix, size));
  file_.read(reinterpret_cast<char*>(header.data()),
             static_cast<std::streamsize>(header.size()));
  if (!file_)
    throw std::runtime_error("cannot read " + path.string());
  header_ = gufo::safetensors::ParseHeader(header, size);
}

std::vector<float> TensorFile::Read(const gufo::safetensors::Tensor& tensor) {
  if (tensor.dtype != gufo::safetensors::Dtype::kF32)
    throw std::runtime_error("not an F32 tensor: " + tensor.name);
  std::vector<float> out((tensor.end - tensor.begin) / sizeof(float));
  file_.seekg(
      static_cast<std::streamoff>(header_.payload_offset + tensor.begin));
  file_.read(reinterpret_cast<char*>(out.data()),
             static_cast<std::streamsize>(out.size() * sizeof(float)));
  if (!file_)
    throw std::runtime_error("cannot read " + tensor.name);
  return out;
}

std::vector<float> TensorFile::Read(std::string_view name,
                                    std::vector<std::uint64_t> shape) {
  for (const auto& tensor : header_.tensors)
    if (tensor.name == name) {
      if (tensor.shape != shape)
        throw std::runtime_error("unexpected shape: " + tensor.name);
      return Read(tensor);
    }
  throw std::runtime_error("no tensor " + std::string(name));
}

namespace {

// From begin on, data is groups of value_heads blocks of size floats; puts
// each group's blocks in the new head order.
std::vector<float> ReorderHeads(std::span<const float> data, std::size_t begin,
                                std::size_t size, std::size_t per_key) {
  const std::size_t value_heads = kKeyHeads * per_key;
  std::vector<float> out(data.begin(), data.end());
  for (std::size_t group = begin; group < data.size();
       group += value_heads * size)
    for (std::size_t head = 0; head < value_heads; ++head)
      std::ranges::copy(
          data.subspan(group + OldHead(head, per_key) * size, size),
          out.begin() + static_cast<std::ptrdiff_t>(group + head * size));
  return out;
}

}  // namespace

std::vector<float> ReorderRows(std::span<const float> data, std::size_t columns,
                               std::size_t first, std::size_t per_key) {
  const std::size_t value_heads = kKeyHeads * per_key;
  const std::size_t begin = first * columns;
  if (begin > data.size() ||
      (data.size() - begin) % (value_heads * columns) != 0)
    throw std::runtime_error("unexpected number of value heads");
  return ReorderHeads(data, begin, (data.size() - begin) / value_heads,
                      per_key);
}

std::vector<float> ReorderColumns(std::span<const float> data,
                                  std::size_t columns, std::size_t per_key) {
  const std::size_t value_heads = kKeyHeads * per_key;
  if (columns % value_heads != 0 || data.size() % columns != 0)
    throw std::runtime_error("unexpected number of value heads");
  return ReorderHeads(data, 0, columns / value_heads, per_key);
}

SpanHead::Linear SpanHead::Load(TensorFile& file, const std::string& name,
                                std::size_t outputs, std::size_t hidden) {
  const auto rows = file.Read(name + ".weight", {outputs, hidden});
  Linear out{outputs, hidden, std::vector<float>(rows.size()),
             file.Read(name + ".bias", {outputs})};
  for (std::size_t o = 0; o < outputs; ++o)
    for (std::size_t i = 0; i < hidden; ++i)
      out.weight[i * outputs + o] = rows[o * hidden + i];
  return out;
}

std::vector<float> SpanHead::Linear::Run(std::span<const float> rows) const {
  const std::size_t count = rows.size() / hidden;
  std::vector<float> out(count * outputs);
  for (std::size_t row = 0; row < count; ++row) {
    float* const to = out.data() + row * outputs;
    std::ranges::copy(bias, to);
    for (std::size_t i = 0; i < hidden; ++i) {
      const float value = rows[row * hidden + i];
      const float* const from = weight.data() + i * outputs;
      for (std::size_t o = 0; o < outputs; ++o)
        to[o] += value * from[o];
    }
  }
  return out;
}

SpanHead::SpanHead(TensorFile& file, std::size_t hidden)
    : hidden_(hidden),
      ts_(Load(file, "ts", kWidth, hidden)),
      te_(Load(file, "te", kWidth, hidden)),
      qs_(Load(file, "qs", kWidth, hidden)),
      qe_(Load(file, "qe", kWidth, hidden)),
      qp_(Load(file, "qp", kWidth, hidden)),
      thresholds_(Load(file, "thresholds", 3, hidden)),
      width_bias_(file.Read("width_bias.weight", {32, 1})),
      start_bias_(file.Read("start_bias", {}).at(0)),
      end_bias_(file.Read("end_bias", {}).at(0)) {}

std::vector<float> SpanHead::TokenWeight() const {
  std::vector<float> out(hidden_ * 2 * kWidth);
  for (std::size_t i = 0; i < hidden_; ++i) {
    std::ranges::copy_n(&ts_.weight[i * kWidth], kWidth, &out[i * 2 * kWidth]);
    std::ranges::copy_n(&te_.weight[i * kWidth], kWidth,
                        &out[i * 2 * kWidth + kWidth]);
  }
  return out;
}

std::vector<float> SpanHead::TokenBias() const {
  std::vector<float> out(ts_.bias);
  out.insert(out.end(), te_.bias.begin(), te_.bias.end());
  return out;
}

std::vector<std::vector<TokenSpan>> SpanHead::Predict(
    std::span<const float> document,
    std::span<const std::vector<float>> markers) const {
  const float scale = std::sqrt(static_cast<float>(kWidth));
  const std::size_t tokens = document.size() / (2 * kWidth);
  const auto ts = [&](std::size_t token) {
    return &document[token * 2 * kWidth];
  };
  const auto te = [&](std::size_t token) {
    return &document[token * 2 * kWidth + kWidth];
  };
  std::vector<std::vector<TokenSpan>> out;
  for (const auto& marker : markers) {
    const auto qs = qs_.Run(marker);
    const auto qe = qe_.Run(marker);
    auto qp = qp_.Run(marker);
    for (float& value : qp)
      value = std::tanh(value);
    const float threshold = thresholds_.Run(marker)[2];
    std::vector<float> start(tokens);
    std::vector<float> end(tokens);
    for (std::size_t i = 0; i < tokens; ++i) {
      start[i] = Dot(qs.data(), ts(i)) / scale + start_bias_;
      end[i] = Dot(qe.data(), te(i)) / scale + end_bias_;
    }
    // A score that is not a number means the GPU pass failed, and would break
    // the sort in Best(): no answer, as in Answer().
    const auto finite = [](float v) { return std::isfinite(v); };
    if (!std::isfinite(threshold) ||
        !std::all_of(start.begin(), start.end(), finite) ||
        !std::all_of(end.begin(), end.end(), finite))
      throw std::runtime_error(
          "the locate head returned a score that is not a number");
    const auto ends = Best(end);
    std::vector<TokenSpan> found;
    for (const std::size_t first : Best(start)) {
      std::array<float, kWidth> left{};
      for (std::size_t i = 0; i < kWidth; ++i)
        left[i] = ts(first)[i] * qp[i];
      for (const std::size_t last : ends) {
        if (last < first || last - first >= kMaxSpan)
          continue;
        const auto width = static_cast<unsigned>(last - first + 1);
        const float score = Dot(left.data(), te(last)) / scale + start[first] +
                            end[last] + width_bias_[std::bit_width(width) - 1];
        const double probability =
            1.0 / (1.0 + std::exp(-static_cast<double>(score - threshold)));
        if (probability >= kCutoff)
          found.push_back({first, last, probability});
      }
    }
    out.push_back(std::move(found));
  }
  return out;
}

}  // namespace gufo::models::pplx_decider
