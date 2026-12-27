// Pure-CPU unit tests for pplx_decider host logic (protocol parsing, request
// caps, locate helpers, image resizing and GGUF probing). Runs with no GPU and
// no model weights.

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/image.hpp"
#include "src/locate.hpp"
#include "src/probe.hpp"
#include "src/protocol.hpp"

namespace {

using gufo::json::Value;
using namespace gufo::models::pplx_decider;

int g_passed = 0;
int g_failed = 0;

void Expect(bool ok, std::string_view promise, std::string_view detail = {}) {
  if (ok) {
    ++g_passed;
    std::cout << "pass  " << promise << '\n';
    return;
  }
  ++g_failed;
  std::cout << "FAIL  " << promise;
  if (!detail.empty())
    std::cout << " (" << detail << ")";
  std::cout << '\n';
}

template<class Ex, class Fn>
void ExpectThrows(Fn&& fn, std::string_view want, std::string_view promise) {
  try {
    fn();
    Expect(false, promise, "did not throw");
  } catch (const Ex& err) {
    const std::string got = err.what();
    Expect(want.empty() || got.find(want) != std::string::npos, promise,
           "got: \"" + got + "\", want: \"" + std::string(want) + "\"");
  } catch (const std::exception& err) {
    Expect(false, promise, std::string("wrong exception type: ") + err.what());
  }
}

bool Near(double a, double b, double tol = 1e-6) {
  return std::abs(a - b) <= tol;
}

Value MakeNoul() {
  Value q = Value::object();
  q["type"] = "noul";
  return q;
}

Value MakeRequest(const std::string& state, Value questions) {
  Value req = Value::object();
  req["state"] = state;
  req["questions"] = std::move(questions);
  return req;
}

// RAII unique temp file so concurrent ctest runs cannot collide or leak files.
struct ScopedTempFile {
  std::filesystem::path path;
  explicit ScopedTempFile(std::string_view tag) {
    static int counter = 0;
    path = std::filesystem::temp_directory_path() /
           ("pplx_decider_test_" + std::to_string(getpid()) + "_" +
            std::to_string(++counter) + "_" + std::string(tag));
  }
  ~ScopedTempFile() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

// Minimal valid GGUF v3 header (0 tensors, 5 metadata entries) to test Probe's
// metadata predicates without needing real model weights.
bool WriteSyntheticGguf(const std::filesystem::path& path,
                        std::string_view arch, std::uint64_t width,
                        std::string_view decision_type,
                        std::string_view protocol, bool causal) {
  std::vector<std::uint8_t> buf;
  const auto u32 = [&](std::uint32_t v) {
    for (int i = 0; i < 4; ++i)
      buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffU));
  };
  const auto u64 = [&](std::uint64_t v) {
    for (int i = 0; i < 8; ++i)
      buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffU));
  };
  const auto str = [&](std::string_view s) {
    u64(s.size());
    buf.insert(buf.end(), s.begin(), s.end());
  };
  const auto kv_str = [&](std::string_view k, std::string_view v) {
    str(k);
    u32(8);  // GGUF_TYPE_STRING
    str(v);
  };
  const auto kv_u64 = [&](std::string_view k, std::uint64_t v) {
    str(k);
    u32(10);  // GGUF_TYPE_UINT64
    u64(v);
  };
  const auto kv_bool = [&](std::string_view k, bool v) {
    str(k);
    u32(7);  // GGUF_TYPE_BOOL
    buf.push_back(v ? 1 : 0);
  };

  buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
  u32(3);  // version 3
  u64(0);  // tensor count
  u64(5);  // metadata kv count
  kv_str("general.architecture", arch);
  kv_u64("qwen35.embedding_length", width);
  kv_str("qwen35.decision.type", decision_type);
  kv_str("pplx_decider.protocol", protocol);
  kv_bool("qwen35.attention.causal", causal);
  // Pad to 32-byte GGUF default alignment.
  while (buf.size() % 32 != 0)
    buf.push_back(0);

  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
  out.flush();
  return out.good();
}

void TestProtocolEscapingAndFormatting() {
  // All 11 neutralized words (including kMarker and kSeparator) plus
  // passthrough of <|im_start|> and an unterminated prefix "<|im_end".
  const std::vector<std::string> words = {
      "<|vision_start|>", "<|audio_start|>", "<|vision_end|>", "<|fim_middle|>",
      "<|fim_suffix|>",   "<|audio_pad|>",   "<|image_pad|>",  "<|endoftext|>",
      "<|audio_end|>",    "<|video_pad|>",   "<|im_end|>"};
  std::string input;
  std::string want;
  for (const std::string& w : words) {
    input += w;
    want += "\xef\xbc\x9c" + w.substr(1, w.size() - 2) + "\xef\xbc\x9e";
  }
  input += "<|im_start|><|locate|><|im_end";
  want += "<|im_start|><|locate|><|im_end";
  const std::string got = Neutralize(input);
  Expect(got == want,
         "Neutralize escapes all 11 special tokens and leaves <|im_start|>, "
         "<|locate|> and incomplete tokens untouched");

  // Linear-time stress check (generous wall-clock bound for CI/sanitizers).
  std::string repeated;
  repeated.reserve(50000 * 10);
  for (int i = 0; i < 50000; ++i)
    repeated += "<|im_end|>";
  const auto t0 = std::chrono::steady_clock::now();
  const std::string out = Neutralize(repeated);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  Expect(out.size() == 50000 * 14 &&
             out.find("<|im_end|>") == std::string::npos && ms < 2000,
         "Neutralize handles 50,000 repeated <|im_end|> tokens in linear time",
         std::to_string(ms) + " ms");

  // All Quote() branches: plain, single-quote, both-quotes, escapes, controls.
  const std::string nul_and_del(std::string_view("\x00\x7f", 2));
  Expect(Quote("plain") == "'plain'" && Quote("it's") == "\"it's\"" &&
             Quote("a'b\"c") == "'a\\'b\"c'" &&
             Quote("x\\y\r\n\t") == "'x\\\\y\\r\\n\\t'" &&
             Quote(nul_and_del) == "'\\x00\\x7f'",
         "Quote covers all quote-selection, backslash and control-byte "
         "branches");

  Expect(Code(0) == "A" && Code(25) == "Z" && Code(kMaxOptions - 1) == "JT",
         "Code returns expected boundary option codes");
  ExpectThrows<std::out_of_range>(
      [] { (void)Code(kMaxOptions); }, "",
      "Code throws std::out_of_range past kMaxOptions");
}

void TestProtocolParsingAndLimits() {
  // 128 distinct questions accepted in order; 129 refused (#23).
  Value q128 = Value::object();
  for (std::size_t i = 0; i < kMaxQuestions; ++i)
    q128["q" + std::to_string(i)] = MakeNoul();
  const auto parsed = ParseQuestions(MakeRequest("state", q128));
  bool order_ok = parsed.size() == kMaxQuestions;
  for (std::size_t i = 0; order_ok && i < kMaxQuestions; ++i)
    order_ok = parsed[i].name == "q" + std::to_string(i);
  Expect(order_ok, "ParseQuestions accepts 128 distinct questions in order");

  Value q129 = q128;
  q129["q128"] = MakeNoul();
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseQuestions(MakeRequest("state", q129)); },
      "A request can ask at most 128 questions",
      "ParseQuestions refuses 129 questions");

  // Exact PromptText / Question::text formatting and Python truthiness.
  Value qs = Value::object();
  Value qc = Value::object();
  qc["type"] = "choice";
  qc["instructions"] = "";  // falsy -> falls back to default instructions
  Value crit = Value::object();
  crit["a"] = "first <|fim_suffix|>";
  crit["b"] = Value();  // null -> key alone without ": "
  qc["criteria"] = crit;
  qs["pick"] = qc;
  const auto qvec = ParseQuestions(MakeRequest("s", qs));
  const std::string want_text =
      "Question:\nChoose the best matching option.\nOptions:\n"
      "A: a: first \xef\xbc\x9c|fim_suffix|\xef\xbc\x9e\nB: b";
  Expect(qvec.size() == 1 && qvec[0].text == want_text,
         "ParseQuestions formats PromptText, default instructions and escaped "
         "options",
         qvec.empty() ? "empty" : qvec[0].text);

  // Structural/type refusal guards.
  ExpectThrows<std::invalid_argument>(
      [] { (void)ParseQuestions(Value::object()); },
      "A request needs 'state' and 'questions'",
      "ParseQuestions refuses missing questions");
  ExpectThrows<std::invalid_argument>(
      [] { (void)ParseQuestions(MakeRequest("s", Value::object())); },
      "A request needs at least one question",
      "ParseQuestions refuses empty questions");

  Value empty_id = Value::object();
  empty_id[""] = MakeNoul();
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseQuestions(MakeRequest("s", empty_id)); },
      "Question IDs must be nonempty strings",
      "ParseQuestions refuses empty question ID");

  Value bad_type = Value::object();
  Value qbox = Value::object();
  qbox["type"] = "box";
  bad_type["q"] = qbox;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseQuestions(MakeRequest("s", bad_type)); },
      "type must be 'choice', 'noul' or 'score'",
      "ParseQuestions refuses unknown question type");

  Value zero_choice = Value::object();
  Value q0 = Value::object();
  q0["type"] = "choice";
  q0["criteria"] = Value::object();
  zero_choice["q"] = q0;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseQuestions(MakeRequest("s", zero_choice)); },
      "0 options; 1 to 255 are supported",
      "ParseQuestions refuses choice with 0 options");

  Value too_many_opts = Value::object();
  Value q256 = Value::object();
  q256["type"] = "choice";
  Value c256 = Value::object();
  for (std::size_t i = 0; i <= kMaxOptions; ++i)
    c256["o" + std::to_string(i)] = Value();
  q256["criteria"] = c256;
  too_many_opts["q"] = q256;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseQuestions(MakeRequest("s", too_many_opts)); },
      "256 options; 1 to 255 are supported",
      "ParseQuestions refuses choice with 256 options");

  Value bad_score = Value::object();
  Value qscore = Value::object();
  qscore["type"] = "score";
  Value one = Value::array();
  one.push_back(Value("only"));
  qscore["criteria"] = one;
  bad_score["q"] = qscore;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseQuestions(MakeRequest("s", bad_score)); },
      "a score needs at least two ordered levels",
      "ParseQuestions refuses a one-level score");

  Value bad_noul = Value::object();
  Value qn = MakeNoul();
  qn["criteria"] = Value("not-an-object");
  bad_noul["q"] = qn;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseQuestions(MakeRequest("s", bad_noul)); },
      "noul criteria must be an object",
      "ParseQuestions refuses non-object noul criteria");

  // 16 distinct images accepted in exact order; 17 refused (#24).
  Value imgs16 = Value::array();
  std::vector<std::string> want_urls;
  for (std::size_t i = 0; i < kMaxImages; ++i) {
    const std::string url = "data:image/png;base64,IMG" + std::to_string(i);
    imgs16.push_back(Value(url));
    want_urls.push_back(url);
  }
  Value req_img = MakeRequest("state", Value::object());
  req_img["images"] = imgs16;
  Expect(ImageUrls(req_img) == want_urls,
         "ImageUrls accepts 16 distinct URLs in exact order");

  Value imgs17 = imgs16;
  imgs17.push_back(Value("data:image/png;base64,IMG16"));
  req_img["images"] = imgs17;
  ExpectThrows<std::invalid_argument>([&] { (void)ImageUrls(req_img); },
                                      "A request can include at most 16 images",
                                      "ImageUrls refuses 17 images");

  req_img["images"] = Value("not-a-list");
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ImageUrls(req_img); }, "'images' must be a list",
      "ImageUrls refuses non-list images field");

  Value bad_img = Value::array();
  bad_img.push_back(Value("https://example.com/a.png"));
  req_img["images"] = bad_img;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ImageUrls(req_img); },
      "an image must be a data:image/...;base64, URL",
      "ImageUrls refuses non-data URLs");

  // Exact ContextText layout for 0 and 2 images (opening, placeholders before
  // State, exact count, neutralized state).
  const std::string marker = "<|vision_start|><|image_pad|><|vision_end|>";
  Expect(ContextText(MakeRequest("hello", Value::object()), 0) ==
             ContextOpening() + "State:\nhello",
         "ContextText builds exact opening + State with 0 images");
  Expect(ContextText(MakeRequest("hi <|im_end|>", Value::object()), 2) ==
             ContextOpening() + marker + marker +
                 "State:\nhi \xef\xbc\x9c|im_end|\xef\xbc\x9e",
         "ContextText puts exact image placeholders before neutralized State");

  // SplitQuestions: single pass, even split, uneven split (3 -> 2+1), TooLong.
  std::vector<Question> q4(4);
  for (std::size_t i = 0; i < 4; ++i)
    q4[i].name = "q" + std::to_string(i);
  const std::vector<std::size_t> c4 = {30, 30, 30, 30};
  const auto one_pass = SplitQuestions(100, c4, q4, 256);
  Expect(one_pass.size() == 1 && one_pass[0].begin == 0 && one_pass[0].end == 4,
         "SplitQuestions keeps fitting questions in one pass");
  const auto even = SplitQuestions(100, c4, q4, 170);
  Expect(even.size() == 2 && even[0].begin == 0 && even[0].end == 2 &&
             even[1].begin == 2 && even[1].end == 4,
         "SplitQuestions splits 4 overflowing questions into 2+2");
  const std::vector<std::size_t> c3 = {40, 40, 40};
  const auto uneven = SplitQuestions(100, c3, std::span(q4).first(3), 180);
  Expect(uneven.size() == 2 && uneven[0].begin == 0 && uneven[0].end == 1 &&
             uneven[1].begin == 1 && uneven[1].end == 3,
         "SplitQuestions handles uneven 3-question split (1+2)");
  ExpectThrows<std::invalid_argument>(
      [&] { (void)SplitQuestions(240, c4, q4, 256); },
      "Question 'q0' needs 270 tokens with the state and images, over the "
      "256-token limit; shorten the state, lower the image resolution or "
      "raise --context",
      "SplitQuestions emits exact TooLong message naming raise --context");
}

void TestProtocolAnswerMath() {
  // Asymmetric noul logits pin p[1] ("true") vs p[0] ("false").
  Question noul;
  noul.name = "n";
  noul.type = "noul";
  noul.keys = {"false", "true"};
  const double want_true = 1.0 / (1.0 + std::exp(-2.0));
  const std::vector<float> favor_true = {0.0F, 2.0F};
  const std::vector<float> favor_false = {2.0F, 0.0F};
  const Value ans_true = Answer(noul, favor_true, 1.0);
  const Value ans_false = Answer(noul, favor_false, 1.0);
  Expect(ans_true.member_str("type") == "noul" &&
             Near(ans_true.find("noul")->as_double(), want_true) &&
             Near(ans_false.find("noul")->as_double(), 1.0 - want_true),
         "Answer maps logit[1] to noul 'true' probability");

  // Choice probabilities, winner, and confidence (2-option and 1-option).
  Question choice;
  choice.name = "c";
  choice.type = "choice";
  choice.keys = {"a", "b"};
  const Value choice_ans = Answer(choice, favor_true, 1.0);
  const double pa = choice_ans.find("probabilities")->find("a")->as_double();
  const double pb = choice_ans.find("probabilities")->find("b")->as_double();
  const double want_conf = (want_true - 0.5) / 0.5;
  Expect(choice_ans.member_str("choice") == "b" && Near(pa, 1.0 - want_true) &&
             Near(pb, want_true) &&
             Near(choice_ans.find("confidence")->as_double(), want_conf),
         "Answer computes exact choice probabilities, winner and confidence");

  Question single_choice;
  single_choice.name = "c1";
  single_choice.type = "choice";
  single_choice.keys = {"only"};
  const std::vector<float> one_logit = {0.5F};
  const Value single_ans = Answer(single_choice, one_logit, 1.0);
  Expect(single_ans.member_str("choice") == "only" &&
             Near(single_ans.find("confidence")->as_double(), 1.0),
         "Answer gives confidence 1.0 for a single-option choice");

  // Score: even spread (score=1, confidence=0) and asymmetric spread (proves
  // weighted mean rather than argmax) + legend echo.
  Question score;
  score.name = "s";
  score.type = "score";
  score.keys = {"0", "1", "2"};
  score.legend = {Value("low"), Value("mid"), Value("high")};
  const std::vector<float> flat = {0.0F, 0.0F, 0.0F};
  const Value flat_ans = Answer(score, flat, 1.0);
  const Value* leg = flat_ans.find("legend");
  Expect(Near(flat_ans.find("score")->as_double(), 1.0) &&
             Near(flat_ans.find("confidence")->as_double(), 0.0) && leg &&
             leg->member_str("0") == "low" && leg->member_str("1") == "mid" &&
             leg->member_str("2") == "high",
         "Answer returns score 1.0, confidence 0.0 and exact legend on flat "
         "logits");

  const std::vector<float> ramp = {0.0F, 1.0F, 2.0F};
  const double e0 = 1.0, e1 = std::exp(1.0), e2 = std::exp(2.0);
  const double z = e0 + e1 + e2;
  const double want_score = (0.0 * e0 + 1.0 * e1 + 2.0 * e2) / z;
  const Value ramp_ans = Answer(score, ramp, 1.0);
  Expect(Near(ramp_ans.find("score")->as_double(), want_score, 1e-5),
         "Answer computes probability-weighted score mean (not argmax)");

  // Error guards: NaN logits, mismatched length, bad/non-finite temperature.
  const std::vector<float> nan_logits = {
      0.0F, std::numeric_limits<float>::quiet_NaN()};
  ExpectThrows<std::runtime_error>([&] { (void)Answer(noul, nan_logits, 1.0); },
                                   "not a number", "Answer refuses NaN logits");
  ExpectThrows<std::invalid_argument>([&] { (void)Answer(noul, ramp, 1.0); },
                                      "one score per option",
                                      "Answer refuses mismatched logit count");
  ExpectThrows<std::invalid_argument>(
      [&] { (void)Answer(noul, favor_true, 0.0); }, "positive temperature",
      "Answer refuses non-positive temperature");
  ExpectThrows<std::invalid_argument>(
      [&] {
        (void)Answer(noul, favor_true,
                     std::numeric_limits<double>::quiet_NaN());
      },
      "positive temperature", "Answer refuses NaN temperature");
}

void TestLocateHelpers() {
  Value loc = Value::object();
  loc["type"] = "locate";
  loc["instructions"] = "Find <|locate|> spans";
  Value blank_loc = Value::object();
  blank_loc["type"] = "locate";
  blank_loc["instructions"] = "  \xc2\xa0\n";  // blank -> falls back to ID
  Value qs = Value::object();
  qs["l"] = loc;
  qs["n"] = MakeNoul();
  qs["fallback_id"] = blank_loc;
  const Value req = MakeRequest("hello <|locate|> world", qs);
  Expect(IsLocate(loc) && !IsLocate(MakeNoul()),
         "IsLocate distinguishes locate from non-locate questions");
  const Value stripped = WithoutLocate(req);
  Expect(stripped.find("questions")->size() == 1 &&
             stripped.find("questions")->find("n") != nullptr,
         "WithoutLocate drops locate questions and keeps others");

  Value no_loc_qs = Value::object();
  no_loc_qs["n"] = MakeNoul();
  const Value unchanged = WithoutLocate(MakeRequest("s", no_loc_qs));
  Expect(unchanged.find("questions")->size() == 1 &&
             unchanged.find("questions")->find("n") != nullptr,
         "WithoutLocate keeps all questions when none are locate");

  // Exact ParseLocate output: full-width replacement, begin char offset, and
  // blank-instructions fallback to question ID.
  const LocateRequest parsed = ParseLocate(req);
  const std::string want_escaped =
      "hello \xef\xbc\x9c|locate|\xef\xbc\x9e world";
  const std::string want_prefix = ContextOpening() + "State:\n";
  Expect(
      parsed.names.size() == 2 && parsed.names[0] == "l" &&
          parsed.names[1] == "fallback_id" &&
          parsed.context == want_prefix + want_escaped &&
          parsed.begin == want_prefix.size() &&
          parsed.texts[0] ==
              "Question:\nLocate verbatim spans:\nFind "
              "\xef\xbc\x9c|locate|\xef\xbc\x9e spans" &&
          parsed.texts[1] == "Question:\nLocate verbatim spans:\nfallback_id",
      "ParseLocate checks exact escaped context, begin offset, "
      "instructions and blank-instruction fallback");

  // Linear-time NeutralizeLocate regression check (#22).
  std::string flood;
  flood.reserve(100000 * 10);
  for (int i = 0; i < 100000; ++i)
    flood += "<|locate|>";
  Value q1 = Value::object();
  q1["k"] = loc;
  const auto t0 = std::chrono::steady_clock::now();
  const LocateRequest big = ParseLocate(MakeRequest(flood, q1));
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  Expect(big.context.size() == want_prefix.size() + 100000 * 14 &&
             big.context.find("<|locate|>") == std::string::npos && ms < 2000,
         "ParseLocate neutralizes 100,000 repeated <|locate|> tokens in "
         "linear time with exact output length",
         std::to_string(ms) + " ms");

  // Test all 3 OR'd preconditions of ParseLocate separately + instructions/ID.
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseLocate(MakeRequest("", q1)); },
      "Locate state must contain text", "ParseLocate refuses empty state");

  Value with_img = MakeRequest("abc", q1);
  Value imgs = Value::array();
  imgs.push_back(Value("data:image/png;base64,AA=="));
  with_img["images"] = imgs;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseLocate(with_img); },
      "Locate requires text state, no images, and at most 128 questions",
      "ParseLocate refuses requests with images");

  Value non_str_state = Value::object();
  non_str_state["state"] = 123.0;
  non_str_state["questions"] = q1;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseLocate(non_str_state); },
      "Locate requires text state, no images, and at most 128 questions",
      "ParseLocate refuses non-string state");

  Value mixed129 = Value::object();
  for (std::size_t i = 0; i < kMaxQuestions; ++i)
    mixed129["n" + std::to_string(i)] = MakeNoul();
  mixed129["l"] = loc;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseLocate(MakeRequest("abc", mixed129)); },
      "Locate requires text state, no images, and at most 128 questions",
      "ParseLocate refuses 128 non-locate + 1 locate (129 total questions)");

  Value bad_inst = Value::object();
  Value bad_loc = Value::object();
  bad_loc["type"] = "locate";
  bad_loc["instructions"] = 42.0;
  bad_inst["k"] = bad_loc;
  ExpectThrows<std::invalid_argument>(
      [&] { (void)ParseLocate(MakeRequest("abc", bad_inst)); },
      "Locate instructions must be text or null",
      "ParseLocate refuses non-string locate instructions");

  // TokenRanges: multi-byte UTF-8, mid-character split, empty piece, mismatch.
  const std::string utf8 =
      "a\xf0\x9f\xa6\x88"
      "b";  // "a" + shark + "b"
  const std::vector<std::string> pieces = {"a", "\xf0\x9f", "\xa6\x88", "",
                                           "b"};
  const auto ranges = TokenRanges(utf8, pieces);
  Expect(ranges.size() == 5 && ranges[0] == CharRange{0, 1} &&
             ranges[1] == CharRange{1, 2} && ranges[2] == CharRange{1, 2} &&
             ranges[3] == CharRange{0, 0} && ranges[4] == CharRange{2, 3},
         "TokenRanges maps split UTF-8 bytes to overlapping char range and "
         "empty piece to {0,0}");
  const std::vector<std::string> short_pieces = {"ab"};
  ExpectThrows<std::invalid_argument>(
      [&] { (void)TokenRanges("abc", short_pieces); }, "NFC text",
      "TokenRanges refuses trailing unmatched text");

  // LocateAnswer: multibyte UTF-8 before & inside span, exact start/end char
  // indices (not byte indices), NBSP trimming, dedup keeping max score.
  // Chars: 0='é'(2B), 1=' ', 2=' ', 3='h', 4='ä'(2B), 5='w', 6='k',
  //        7=NBSP(2B), 8=' '.
  const std::string text = "\xc3\xa9  h\xc3\xa4wk\xc2\xa0 ";
  const std::vector<CharRange> offsets = {{0, 1}, {1, 3}, {3, 7}, {7, 9}};
  const std::vector<TokenSpan> spans = {{1, 3, 0.7}, {2, 2, 0.9}, {1, 1, 0.8}};
  const Value ans = LocateAnswer(text, offsets, spans);
  const Value* list = ans.find("spans");
  Expect(list && list->size() == 1 &&
             list->items()[0].find("start")->as_double() == 3.0 &&
             list->items()[0].find("end")->as_double() == 7.0 &&
             list->items()[0].member_str("text") == "h\xc3\xa4wk" &&
             Near(list->items()[0].find("score")->as_double(), 0.9),
         "LocateAnswer trims NBSP, deduplicates with max score, and reports "
         "character start/end indices across multibyte UTF-8");

  // ReorderColumns & ReorderRows: verify exact OldHead permutation for both
  // Flash (per_key=2) and 27B (per_key=3), plus first-row offset and guards.
  auto old_head = [](std::size_t h, std::size_t per_key) {
    return (h % 16) * per_key + (h / 16);
  };
  std::vector<float> col32(32);
  std::iota(col32.begin(), col32.end(), 0.0F);
  const auto got32 = ReorderColumns(col32, 32, 2);
  bool perm2_ok = got32.size() == 32;
  for (std::size_t h = 0; perm2_ok && h < 32; ++h)
    perm2_ok = got32[h] == static_cast<float>(old_head(h, 2));
  Expect(perm2_ok, "ReorderColumns permutes Flash value heads (per_key=2)");

  std::vector<float> col48(48);
  std::iota(col48.begin(), col48.end(), 0.0F);
  const auto got48 = ReorderColumns(col48, 48, 3);
  bool perm3_ok = got48.size() == 48;
  for (std::size_t h = 0; perm3_ok && h < 48; ++h)
    perm3_ok = got48[h] == static_cast<float>(old_head(h, 3));
  Expect(perm3_ok, "ReorderColumns permutes 27B value heads (per_key=3)");

  // ReorderRows with first=1 (1 prefix row untouched, 32 head rows permuted).
  std::vector<float> rows33(33 * 2);
  std::iota(rows33.begin(), rows33.end(), 0.0F);
  const auto got_rows = ReorderRows(rows33, 2, 1, 2);
  bool rows_ok =
      got_rows.size() == 66 && got_rows[0] == 0.0F && got_rows[1] == 1.0F;
  for (std::size_t h = 0; rows_ok && h < 32; ++h) {
    const std::size_t src = 1 + old_head(h, 2);
    rows_ok = got_rows[(1 + h) * 2] == static_cast<float>(src * 2) &&
              got_rows[(1 + h) * 2 + 1] == static_cast<float>(src * 2 + 1);
  }
  Expect(rows_ok,
         "ReorderRows preserves prefix rows before first and permutes head "
         "rows");

  ExpectThrows<std::runtime_error>(
      [&] { (void)ReorderColumns(col32, 30, 2); },
      "unexpected number of value heads",
      "ReorderColumns refuses non-divisible column width");
  ExpectThrows<std::runtime_error>(
      [&] { (void)ReorderRows(rows33, 2, 2, 2); },
      "unexpected number of value heads",
      "ReorderRows refuses non-divisible remaining rows");
}

void TestImageResize() {
  // 1x1 upscales to 256x256 (65,536 min pixels) preserving uniform color across
  // every pixel, not just pixel 0.
  gufo::core::Image tiny{1, 1, {42, 100, 200}};
  const gufo::core::Image grown = Resize(tiny);
  bool all_match = grown.width == 256 && grown.height == 256 &&
                   grown.pixels.size() == std::size_t{256} * 256 * 3;
  for (std::size_t i = 0; all_match && i < grown.pixels.size(); i += 3)
    all_match = grown.pixels[i] == 42 && grown.pixels[i + 1] == 100 &&
                grown.pixels[i + 2] == 200;
  Expect(all_match,
         "Resize upscales 1x1 image to 256x256 with uniform color everywhere");

  // Non-square identity (640x480 = 307,200 px, multiples of 32): catches any
  // width/height swap or broken Turn().
  gufo::core::Image rect{640, 480, std::vector<std::uint8_t>(640ULL * 480 * 3)};
  for (std::uint32_t y = 0; y < 480; ++y)
    for (std::uint32_t x = 0; x < 640; ++x) {
      const std::size_t at = (std::size_t{y} * 640 + x) * 3;
      rect.pixels[at] = static_cast<std::uint8_t>(x % 251);
      rect.pixels[at + 1] = static_cast<std::uint8_t>(y % 251);
      rect.pixels[at + 2] = static_cast<std::uint8_t>((x + y) % 251);
    }
  const gufo::core::Image same = Resize(rect);
  Expect(same.width == 640 && same.height == 480 && same.pixels == rect.pixels,
         "Resize leaves in-bounds non-square 640x480 image byte-identical");

  // Non-square downscale (2560x1280 -> 1792x896) with 1px stripes to verify
  // aspect ratio preservation AND antialiased bicubic resampling (intermediate
  // grays, not nearest-neighbor 0/255).
  gufo::core::Image wide{2560, 1280,
                         std::vector<std::uint8_t>(2560ULL * 1280 * 3)};
  for (std::uint32_t y = 0; y < 1280; ++y)
    for (std::uint32_t x = 0; x < 2560; ++x) {
      const std::uint8_t v = (x % 2 == 0) ? 0 : 255;
      const std::size_t at = (std::size_t{y} * 2560 + x) * 3;
      wide.pixels[at] = wide.pixels[at + 1] = wide.pixels[at + 2] = v;
    }
  const gufo::core::Image shrunk = Resize(wide);
  bool has_midgray = false;
  for (const std::uint8_t p : shrunk.pixels)
    if (p > 20 && p < 235) {
      has_midgray = true;
      break;
    }
  Expect(shrunk.width == 1792 && shrunk.height == 896 && has_midgray,
         "Resize downscales 2560x1280 to 1792x896 with antialiased bicubic "
         "interpolation");

  // Exact aspect-ratio boundary: 200:1 accepted, 201:1 refused; empty refused.
  gufo::core::Image max_aspect{200, 1, std::vector<std::uint8_t>(200 * 3, 64)};
  const gufo::core::Image ok_aspect = Resize(max_aspect);
  Expect(ok_aspect.width > ok_aspect.height && ok_aspect.width % 32 == 0 &&
             ok_aspect.height % 32 == 0,
         "Resize accepts exact 200:1 aspect ratio boundary");

  ExpectThrows<std::invalid_argument>(
      [] { (void)Resize(gufo::core::Image{0, 0, {}}); },
      "invalid image dimensions or aspect ratio", "Resize refuses empty image");
  ExpectThrows<std::invalid_argument>(
      [] {
        (void)Resize(
            gufo::core::Image{1, 201, std::vector<std::uint8_t>(201 * 3, 0)});
      },
      "invalid image dimensions or aspect ratio",
      "Resize refuses aspect ratio over 200:1");
}

void TestProbeValidation() {
  std::string err;
  Expect(!Probe("/nonexistent/pplx_decider_probe_test.gguf") &&
             !Resolve("/nonexistent/pplx_decider_probe_test.gguf", &err) &&
             err.find("not a pplx-decider GGUF") != std::string::npos,
         "Probe and Resolve refuse a missing path cleanly");

  {
    ScopedTempFile bad("not_gguf.bin");
    std::ofstream out(bad.path, std::ios::binary);
    out << "not a gguf file";
    out.flush();
    Expect(out.good(), "Test fixture wrote temporary non-GGUF file");
    err.clear();
    Expect(!Probe(bad.path.string()) && !Resolve(bad.path.string(), &err) &&
               err.find("not a pplx-decider GGUF") != std::string::npos,
           "Probe and Resolve refuse a non-GGUF file cleanly");
  }

  // Positive acceptance for both valid model widths (Flash 2560, 27B 5120).
  for (const std::uint64_t width : {std::uint64_t{2560}, std::uint64_t{5120}}) {
    ScopedTempFile ok_file("valid_" + std::to_string(width) + ".gguf");
    const bool wrote =
        WriteSyntheticGguf(ok_file.path, "qwen35", width, "pplx-decider",
                           "joint-chunked-readout-v1", false);
    err.clear();
    Expect(wrote && Probe(ok_file.path.string()) &&
               Resolve(ok_file.path.string(), &err) && err.empty(),
           "Probe and Resolve accept valid synthetic GGUF with width " +
               std::to_string(width));
  }

  // Negative rejection for each of Probe's 5 metadata predicates individually.
  struct BadMeta {
    std::string_view label;
    std::string_view arch;
    std::uint64_t width;
    std::string_view dtype;
    std::string_view proto;
    bool causal;
  };
  const std::vector<BadMeta> bad_cases = {
      {"wrong architecture", "llama", 2560, "pplx-decider",
       "joint-chunked-readout-v1", false},
      {"wrong width", "qwen35", 4096, "pplx-decider",
       "joint-chunked-readout-v1", false},
      {"wrong decision type", "qwen35", 2560, "other",
       "joint-chunked-readout-v1", false},
      {"wrong protocol", "qwen35", 2560, "pplx-decider", "v0", false},
      {"causal attention enabled", "qwen35", 2560, "pplx-decider",
       "joint-chunked-readout-v1", true},
  };
  for (const BadMeta& c : bad_cases) {
    ScopedTempFile f("bad.gguf");
    const bool wrote =
        WriteSyntheticGguf(f.path, c.arch, c.width, c.dtype, c.proto, c.causal);
    err.clear();
    Expect(wrote && !Probe(f.path.string()) &&
               !Resolve(f.path.string(), &err) &&
               err.find("not a pplx-decider GGUF") != std::string::npos,
           std::string("Probe refuses synthetic GGUF with ") +
               std::string(c.label));
  }
}

}  // namespace

int main() {
  TestProtocolEscapingAndFormatting();
  TestProtocolParsingAndLimits();
  TestProtocolAnswerMath();
  TestLocateHelpers();
  TestImageResize();
  TestProbeValidation();
  std::cout << g_passed << " passed, " << g_failed << " failed\n";
  return g_failed == 0 ? 0 : 1;
}
