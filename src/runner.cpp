#include "runner.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/families/qwen/vision/encoder.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/options.hpp>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "image.hpp"
#include "locate.hpp"
#include "locate_adapter.hpp"
#include "probe.hpp"
#include "protocol.hpp"

namespace gufo::models::pplx_decider {
namespace {

using gufo::json::Value;
using gufo::tokenization::TokenId;
namespace vision = gufo::models::qwen::vision;

// The noncausal prompt must fit in one GPU batch; mirrored in tests/run.py
// and tests/bench.py.
constexpr std::size_t kMaxTokens = 32768;

// The context, then the chunks in range; ends holds the context's end, then
// each chunk's.
std::pair<std::vector<TokenId>, std::vector<std::uint32_t>> Assemble(
    const std::vector<TokenId>& context,
    const std::vector<std::vector<TokenId>>& chunks, const Range& range) {
  std::vector<TokenId> prompt = context;
  std::vector<std::uint32_t> ends{static_cast<std::uint32_t>(prompt.size())};
  for (std::size_t i = range.begin; i < range.end; ++i) {
    prompt.insert(prompt.end(), chunks[i].begin(), chunks[i].end());
    ends.push_back(static_cast<std::uint32_t>(prompt.size()));
  }
  return {std::move(prompt), std::move(ends)};
}

class Runner final : public gufo::ext::DecisionRunner {
public:
  Runner(std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer,
         std::unique_ptr<Engine> engine,
         std::shared_ptr<const vision_copy::PictureEncoder> encoder,
         std::size_t max_tokens, bool isolated,
         std::map<std::string, double> temperatures,
         std::unique_ptr<LocateAdapter> locate)
      : tokenizer_(std::move(tokenizer)),
        engine_(std::move(engine)),
        encoder_(std::move(encoder)),
        max_tokens_(max_tokens),
        isolated_(isolated),
        temperatures_(std::move(temperatures)),
        locate_(std::move(locate)) {
    const std::size_t vocab = engine_->Vocab();
    const auto check = [&](TokenId id, std::string_view text) {
      if (std::size_t{id} >= vocab)
        throw std::runtime_error("token exceeds the model's vocabulary: " +
                                 std::string(text));
      return id;
    };
    for (std::size_t i = 0; i < kMaxOptions; ++i)
      codes_.push_back(check(Single(Code(i)), Code(i)));
    separator_ = check(Single(kSeparator), kSeparator);
    marker_ = check(Single(kMarker), kMarker);
  }

  Value Decide(const Value& request) override {
    // gufo 0.40.0 sends one request at a time; the lock keeps the model's
    // buffers safe if a later gufo does not.
    const std::lock_guard lock(mutex_);
    const Value* questions = request.find("questions");
    std::size_t located = 0;
    if (questions && questions->is_object())
      for (const auto& [name, question] : questions->members())
        located += IsLocate(question) ? 1 : 0;
    if (located == 0) {
      const Decided decided = DecideOptions(request);
      return Finish(decided.answers, decided.tokens, decided.sequences);
    }
    if (!locate_)
      throw std::invalid_argument("locate questions need --decider-locate");
    // Every check before any run.
    const LocatePlan plan = PlanLocate(request);
    Decided decided{Value::object(), 0, 0};
    if (located < questions->size())
      decided = DecideOptions(WithoutLocate(request));
    const auto spans = Locate(plan);
    // Answers in the request's order.
    Value ordered = Value::object();
    std::size_t next = 0;
    for (const auto& [name, question] : questions->members())
      ordered[name] =
          IsLocate(question) ? spans[next++] : *decided.answers.find(name);
    std::size_t tokens = decided.tokens;
    for (const Range& range : plan.sequences)
      tokens += plan.Tokens(range);
    return Finish(ordered, tokens, decided.sequences + plan.sequences.size());
  }

  bool Multimodal() const override { return encoder_ != nullptr; }
  std::string ModelId() const override {
    return engine_->Width() == kWidth27B ? "pplx-decider-v1.3"
                                         : "pplx-decider-flash-v1.3";
  }

private:
  // Answers to the questions that are not locate ones, and what they cost.
  struct Decided {
    Value answers;
    std::size_t tokens;
    std::size_t sequences;
  };

  struct LocatePlan {
    LocateRequest request;
    std::vector<TokenId> context;
    std::vector<std::size_t> positions;  // tokens of the state
    std::vector<CharRange> offsets;      // their characters in the state
    std::vector<std::vector<TokenId>> chunks;
    std::vector<Range> sequences;

    std::size_t Tokens(const Range& range) const {
      std::size_t out = context.size();
      for (std::size_t i = range.begin; i < range.end; ++i)
        out += chunks[i].size();
      return out;
    }
  };

  // Every check that does not need the model.
  LocatePlan PlanLocate(const Value& request) const {
    LocatePlan plan;
    plan.request = ParseLocate(request);
    const LocateRequest& parsed = plan.request;
    plan.context = Encode(parsed.context);
    std::vector<std::string> pieces;
    for (const TokenId token : plan.context)
      pieces.push_back(tokenizer_->DecodeTokenCopy(token));
    const auto ranges = TokenRanges(parsed.context, pieces);
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      const auto [a, b] = ranges[i];
      if (a >= b || b <= parsed.begin)
        continue;
      plan.positions.push_back(i);
      plan.offsets.emplace_back(std::max(a, parsed.begin) - parsed.begin,
                                b - parsed.begin);
    }
    plan.context.push_back(separator_);
    std::vector<std::size_t> lengths;
    std::vector<Question> names;
    for (std::size_t i = 0; i < parsed.names.size(); ++i) {
      plan.chunks.push_back(Encode(parsed.texts[i]));
      plan.chunks.back().push_back(locate_->marker());
      lengths.push_back(plan.chunks.back().size());
      names.emplace_back().name = parsed.names[i];
    }
    // The reference's own reason when one locate question cannot fit.
    for (const std::size_t length : lengths)
      if (plan.context.size() + length > max_tokens_)
        throw std::invalid_argument(
            "Locate input exceeds max_length (" +
            std::to_string(plan.context.size() + length) + " > " +
            std::to_string(max_tokens_) + ")");
    plan.sequences =
        SplitQuestions(plan.context.size(), lengths, names, max_tokens_);
    return plan;
  }

  // One answer per question. Always the isolated layout, in its own pass.
  std::vector<Value> Locate(const LocatePlan& plan) {
    const std::size_t width = engine_->Width();
    engine_->SetImages(nullptr);
    std::vector<Value> out;
    for (const Range& range : plan.sequences) {
      const auto [prompt, ends] = Assemble(plan.context, plan.chunks, range);
      // Each marker's row: the last token of its question.
      std::vector<std::size_t> marker_rows;
      for (const std::uint32_t end : std::span(ends).subspan(1))
        marker_rows.push_back(end - 1);
      const auto rows =
          engine_->Locate(prompt, ends, plan.positions, marker_rows);
      std::vector<std::vector<float>> markers;
      for (std::size_t at = 0; at < rows.markers.size(); at += width)
        markers.emplace_back(rows.markers.begin() + at,
                             rows.markers.begin() + at + width);
      const auto predicted = locate_->head().Predict(rows.projections, markers);
      for (const auto& spans : predicted)
        out.push_back(LocateAnswer(plan.request.state, plan.offsets, spans));
    }
    return out;
  }

  Decided DecideOptions(const Value& request) {
    // Questions first: a bad one fails before any picture is decoded.
    const auto questions = ParseQuestions(request);
    auto [context, images] = EncodeContext(request);
    context.push_back(separator_);

    // Check every question before running any.
    std::vector<std::vector<TokenId>> chunks;
    std::vector<std::size_t> lengths;
    for (const Question& question : questions) {
      chunks.push_back(Encode(question.text));
      chunks.back().push_back(marker_);
      lengths.push_back(chunks.back().size());
    }
    std::vector<Range> sequences;
    if (isolated_)
      sequences =
          SplitQuestions(context.size(), lengths, questions, max_tokens_);
    else
      for (std::size_t i = 0; i < questions.size(); ++i)
        if (context.size() + chunks[i].size() > max_tokens_)
          throw std::invalid_argument(TooLong(questions[i].name,
                                              context.size() + chunks[i].size(),
                                              max_tokens_));

    engine_->SetImages(std::move(images));
    Value answers = Value::object();
    std::size_t total = 0;
    if (isolated_) {
      // One pass per sequence; a lone question is the plain layout.
      for (const Range& range : sequences) {
        const auto [prompt, ends] = Assemble(context, chunks, range);
        total += prompt.size();
        std::size_t widest = 0;
        for (std::size_t i = range.begin; i < range.end; ++i)
          widest = std::max(widest, questions[i].keys.size());
        const auto wanted = std::span(codes_).first(widest);
        const auto rows = range.end - range.begin == 1
                              ? std::vector<std::vector<float>>{engine_->Scores(
                                    prompt, wanted)}
                              : engine_->IsolatedScores(prompt, ends, wanted);
        for (std::size_t i = range.begin; i < range.end; ++i) {
          const auto& row = rows[i - range.begin];
          answers[questions[i].name] = Answer(
              questions[i], std::span(row).first(questions[i].keys.size()),
              temperatures_.at(questions[i].type));
        }
      }
      return {answers, total, sequences.size()};
    }
    // Each prompt is the shared context plus one question: append the
    // question, then cut back to the context, so the context is never copied.
    const std::size_t shared = context.size();
    for (std::size_t i = 0; i < questions.size(); ++i) {
      context.resize(shared);
      context.insert(context.end(), chunks[i].begin(), chunks[i].end());
      total += context.size();
      const auto logits = engine_->Scores(
          context, std::span(codes_).first(questions[i].keys.size()));
      answers[questions[i].name] =
          Answer(questions[i], logits, temperatures_.at(questions[i].type));
    }
    return {answers, total, questions.size()};
  }

  static Value Finish(const Value& answers, std::size_t tokens,
                      std::size_t sequences) {
    Value usage = Value::object();
    usage["input_tokens"] = static_cast<double>(tokens);
    usage["output_tokens"] = 0.0;
    usage["sequences"] = static_cast<double>(sequences);
    Value out = Value::object();
    out["answers"] = answers;
    out["usage"] = usage;
    return out;
  }

  std::vector<TokenId> Encode(std::string_view text) const {
    return tokenizer_->Encode(
        text,
        {.add_bos = false, .add_eos = false, .parse_special_tokens = true});
  }

  // The context's tokens, with each image placeholder widened to its image's
  // size. The prompt is null without images.
  std::pair<std::vector<TokenId>, std::shared_ptr<const vision::Prompt>>
  EncodeContext(const Value& request) const {
    const auto urls = ImageUrls(request);
    auto tokens = Encode(ContextText(request, urls.size()));
    if (urls.empty())
      return {std::move(tokens), nullptr};
    if (!encoder_)
      throw std::invalid_argument("images need the model's mmproj file");
    constexpr auto kCell = vision::kPatchSize * vision::kMergeSize;
    // Resize() enforces at least 65,536 pixels (64 cells of 32x32) per image.
    constexpr std::size_t kMinImageTokens = 64;
    const auto images_too_long = [&]() {
      return "Images and state exceed the " + std::to_string(max_tokens_) +
             "-token limit; send fewer images, lower the image resolution or "
             "raise --context";
    };
    if (urls.size() > max_tokens_ / kMinImageTokens ||
        tokens.size() + urls.size() * (kMinImageTokens - 1) >= max_tokens_)
      throw std::invalid_argument(images_too_long());
    auto prompt = std::make_shared<vision::Prompt>();
    std::vector<TokenId> out;
    gufo::core::ImageReadBudget budget;
    std::size_t next = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const TokenId token = tokens[i];
      if (token != static_cast<TokenId>(vision::kImageToken)) {
        out.push_back(token);
        continue;
      }
      const auto bytes = gufo::core::ReadImageUrl(urls.at(next++), budget);
      auto pixels = std::make_shared<const gufo::core::Image>(
          Resize(gufo::core::DecodeImage(bytes)));
      const vision::ImageGrid grid{static_cast<std::uint32_t>(out.size()),
                                   pixels->height / kCell,
                                   pixels->width / kCell};
      out.insert(out.end(), std::size_t{grid.height} * grid.width, token);
      prompt->rope.images.push_back(grid);
      prompt->images.push_back({std::move(pixels), grid, {}});
      const std::size_t remaining = urls.size() - next;
      const std::size_t tail = tokens.size() - 1 - i;
      if (remaining > 0 &&
          out.size() + tail + remaining * (kMinImageTokens - 1) >= max_tokens_)
        throw std::invalid_argument(images_too_long());
    }
    if (next != urls.size())
      throw std::logic_error("an image placeholder was lost");
    // Too long a context is refused by the question check that follows, with
    // the reference's reason, before anything runs on the GPU.
    return {std::move(out), std::move(prompt)};
  }

  TokenId Single(std::string_view text) const {
    const auto ids = Encode(text);
    if (ids.size() != 1)
      throw std::runtime_error("not a single token: " + std::string(text));
    return ids[0];
  }

  std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer_;
  std::unique_ptr<Engine> engine_;
  std::mutex mutex_;
  std::shared_ptr<const vision_copy::PictureEncoder> encoder_;
  std::size_t max_tokens_;
  bool isolated_;
  std::map<std::string, double> temperatures_;
  std::unique_ptr<LocateAdapter> locate_;
  std::vector<TokenId> codes_;
  TokenId separator_{};
  TokenId marker_{};
};

}  // namespace

std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  std::string reason;
  try {
    std::shared_ptr<const gufo::core::GgufReader> reader =
        gufo::core::GgufReader::OpenFile(std::string(options.model_root),
                                         &reason);
    if (!reader)
      throw std::runtime_error(reason);
    std::map<std::string, double> temperatures;
    for (const char* type : {"choice", "score", "noul"}) {
      const auto value = reader->GetMetadataFloat32(
          std::string("qwen35.decision.temperature.") + type);
      if (!value)
        throw std::runtime_error(std::string("no temperature for ") + type);
      temperatures[type] = *value;
    }
    const std::size_t limit =
        std::min<std::size_t>(options.maximum_context_tokens, kMaxTokens);
    auto tokenizer =
        gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &reason);
    if (!tokenizer)
      throw std::runtime_error(reason);
    // The 27B reads pictures with Gufo's encoder, Flash with our copy.
    const auto hidden = static_cast<std::uint32_t>(
        reader->GetMetadataUint64("qwen35.embedding_length").value_or(0));
    std::shared_ptr<const vision_copy::PictureEncoder> encoder;
    if (hidden != kWidth27B) {
      if (auto copy = vision_copy::Encoder::Open(
              std::string(options.model_root), options.projector_path, hidden))
        encoder =
            std::make_shared<vision_copy::PictureEncoder>(std::move(copy));
    } else if (auto own =
                   vision::Encoder::Open(std::string(options.model_root),
                                         options.projector_path, hidden)) {
      encoder = std::make_shared<vision_copy::PictureEncoder>(std::move(own));
    }
    // Chosen at load, as in Perplexity's server.
    bool isolated = false;
    if (const auto* mode = gufo::ext::FindOption<std::string>(
            options.provider_options, "--decider-mode")) {
      if (*mode != "separate" && *mode != "isolated")
        throw std::runtime_error("--decider-mode must be separate or isolated");
      isolated = *mode == "isolated";
    }
    auto engine = std::make_unique<Engine>(std::move(reader), encoder, limit);
    std::unique_ptr<LocateAdapter> locate;
    if (const auto* given = gufo::ext::FindOption<std::string>(
            options.provider_options, "--decider-locate")) {
      // The locate-span folder, or its locate_config.json: gufo model
      // install fills an option with a file, never a subfolder.
      std::filesystem::path folder = *given;
      if (std::filesystem::is_regular_file(folder))
        folder = folder.parent_path();
      locate = std::make_unique<LocateAdapter>(*engine, folder);
    }
    return std::make_unique<Runner>(std::move(tokenizer), std::move(engine),
                                    std::move(encoder), limit, isolated,
                                    std::move(temperatures), std::move(locate));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::pplx_decider
