// VietTiny-TTS for C++17: text in, 24 kHz mono float audio out, piece by piece.
#pragma once
#include <onnxruntime_cxx_api.h>
#include <zlib.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "quickjs.h"

namespace viettiny {
namespace fs = std::filesystem;
constexpr int kSampleRate = 24000;

inline std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  return {std::istreambuf_iterator<char>(f), {}};
}

inline std::string gunzip(const std::string& in) {
  z_stream z{};
  if (inflateInit2(&z, 15 + 16) != Z_OK) throw std::runtime_error("zlib");
  z.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(in.data()));
  z.avail_in = static_cast<uInt>(in.size());
  std::string out;
  std::vector<char> buf(1 << 18);
  int r;
  do {
    z.next_out = reinterpret_cast<Bytef*>(buf.data());
    z.avail_out = static_cast<uInt>(buf.size());
    r = inflate(&z, Z_NO_FLUSH);
    out.append(buf.data(), buf.size() - z.avail_out);
  } while (r == Z_OK);
  inflateEnd(&z);
  if (r != Z_STREAM_END) throw std::runtime_error("damaged .gz file");
  return out;
}

inline Ort::Session open_model(Ort::Env& env, const fs::path& p, int threads) {
  Ort::SessionOptions o;
  o.SetIntraOpNumThreads(threads);
  o.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  return Ort::Session(env, p.c_str(), o);
}

template <class T>
Ort::Value tensor(T* data, size_t n, std::vector<int64_t> shape) {
  static const auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return Ort::Value::CreateTensor<T>(cpu, data, n, shape.data(), shape.size());
}

struct Passage {
  bool english;
  std::vector<int64_t> ids;
};

/// Text -> phoneme ids, by running web/g2p.js in QuickJS. Use it from the thread that made it.
class TextReader {
 public:
  TextReader(Ort::Env& env, const fs::path& web, const fs::path& bridge, const std::string& vocab) {
    if (fs::exists(web / "letters.onnx")) letters_ = std::make_unique<Ort::Session>(open_model(env, web / "letters.onnx", 1));
    rt_ = JS_NewRuntime();
    JS_SetMaxStackSize(rt_, 0);
    ctx_ = JS_NewContext(rt_);
    JS_SetContextOpaque(ctx_, this);
    JSValue global = JS_GetGlobalObject(ctx_);
    if (letters_) JS_SetPropertyStr(ctx_, global, "runLetters", JS_NewCFunction(ctx_, run_letters, "runLetters", 1));
    JS_FreeValue(ctx_, global);
    const std::string code = read_file(web / "g2p.js") + "\n" + read_file(bridge);
    finish(JS_Eval(ctx_, code.c_str(), code.size(), "g2p.js", JS_EVAL_TYPE_MODULE));
    call("open", {gunzip(read_file(web / "lexicon.txt.gz")), vocab});
  }
  ~TextReader() {
    JS_FreeContext(ctx_);
    JS_FreeRuntime(rt_);
  }
  TextReader(const TextReader&) = delete;
  TextReader& operator=(const TextReader&) = delete;

  std::vector<Passage> read(const std::string& text) {
    call("read", {text});
    JSValue global = JS_GetGlobalObject(ctx_), r = JS_GetPropertyStr(ctx_, global, "result");
    const char* s = JS_ToCString(ctx_, r);
    std::istringstream lines(s ? s : "");
    JS_FreeCString(ctx_, s);
    JS_FreeValue(ctx_, r);
    JS_FreeValue(ctx_, global);
    std::vector<Passage> out;
    for (std::string line; std::getline(lines, line);) {
      std::istringstream f(line);
      int english;
      if (!(f >> english)) continue;
      out.push_back({english != 0, {std::istream_iterator<int64_t>(f), {}}});
    }
    return out;
  }

 private:
  [[noreturn]] void fail(JSValue e) {
    const char* s = JS_ToCString(ctx_, e);
    std::string m = s ? s : "JavaScript error";
    JS_FreeCString(ctx_, s);
    JS_FreeValue(ctx_, e);
    throw std::runtime_error(m);
  }
  /// Run what is still waiting, then look at the promise.
  void finish(JSValue v) {
    if (JS_IsException(v)) fail(JS_GetException(ctx_));
    JSContext* c;
    while (JS_ExecutePendingJob(rt_, &c) > 0) {
    }
    if (JS_PromiseState(ctx_, v) == JS_PROMISE_REJECTED) {
      JSValue e = JS_PromiseResult(ctx_, v);
      JS_FreeValue(ctx_, v);
      fail(e);
    }
    JS_FreeValue(ctx_, v);
  }
  void call(const char* name, const std::vector<std::string>& args) {
    JS_UpdateStackTop(rt_);
    JSValue global = JS_GetGlobalObject(ctx_), f = JS_GetPropertyStr(ctx_, global, name);
    std::vector<JSValue> a;
    for (auto& s : args) a.push_back(JS_NewStringLen(ctx_, s.data(), s.size()));
    JSValue r = JS_Call(ctx_, f, global, static_cast<int>(a.size()), a.data());
    for (auto& x : a) JS_FreeValue(ctx_, x);
    JS_FreeValue(ctx_, f);
    JS_FreeValue(ctx_, global);
    finish(r);
  }
  static JSValue run_letters(JSContext* ctx, JSValueConst, int, JSValueConst* argv) {
    auto* self = static_cast<TextReader*>(JS_GetContextOpaque(ctx));
    int64_t n = 0;
    JS_GetLength(ctx, argv[0], &n);
    std::vector<int64_t> ids(n);
    for (int64_t i = 0; i < n; i++) {
      JSValue x = JS_GetPropertyInt64(ctx, argv[0], i);
      JS_ToInt64(ctx, &ids[i], x);
      JS_FreeValue(ctx, x);
    }
    try {
      const char *in = "letters", *out = "sounds";
      Ort::Value x = tensor(ids.data(), ids.size(), {1, n});
      auto y = self->letters_->Run({}, &in, &x, 1, &out, 1);
      const auto shape = y[0].GetTensorTypeAndShapeInfo().GetShape();
      JSValue r = JS_NewArray(ctx);
      JS_SetPropertyUint32(ctx, r, 0, JS_NewArrayBufferCopy(ctx, reinterpret_cast<const uint8_t*>(y[0].GetTensorData<float>()), shape[1] * shape[2] * sizeof(float)));
      JS_SetPropertyUint32(ctx, r, 1, JS_NewInt64(ctx, shape[1]));
      JS_SetPropertyUint32(ctx, r, 2, JS_NewInt64(ctx, shape[2]));
      return r;
    } catch (const std::exception& e) {
      return JS_ThrowInternalError(ctx, "letters.onnx: %s", e.what());
    }
  }

  JSRuntime* rt_ = nullptr;
  JSContext* ctx_ = nullptr;
  std::unique_ptr<Ort::Session> letters_;
};

class VietTiny {
 public:
  using Sink = std::function<void(const float*, size_t)>;

  /// repo: the VietTiny-TTS folder. threads: 0 = as many as there are cores.
  explicit VietTiny(const fs::path& repo, int threads = 0, const std::string& model = "viettiny_int8.onnx")
      : dir_(repo / "models/viettiny"),
        main_(open_model(env_, dir_ / model, threads)),
        rhythm_(open_model(env_, dir_ / "viettiny_rhythm.onnx", 1)),
        reader_(env_, repo / "web", repo / "examples/native/bridge.js", read_file(dir_ / "vocab.json")) {
    Ort::AllocatorWithDefaultOptions a;
    // Every input beyond the five of the text is a state: it starts at zero and comes back as "new_<name>".
    for (size_t i = 0; i < main_.GetInputCount(); i++) {
      std::string n = main_.GetInputNameAllocated(i, a).get();
      if (n == "phoneme_chunk" || n == "voice_vec" || n == "commit_len" || n == "hint" || n == "log_dur") continue;
      const auto type = main_.GetInputTypeInfo(i);
      const auto info = type.GetTensorTypeAndShapeInfo();
      auto shape = info.GetShape();
      for (auto& d : shape) d = std::max<int64_t>(d, 1);
      states_.push_back({n, "new_" + n, shape, info.GetElementType()});
    }
  }

  std::vector<Passage> read(const std::string& text) { return reader_.read(text); }

  /// Give the audio to sink as soon as each piece is ready.
  void stream(const std::string& text, const std::string& voice, const Sink& sink) {
    bool first = true;
    for (const auto& p : read(text)) {
      if (!first) sink(std::vector<float>(kSampleRate / 5).data(), kSampleRate / 5);
      first = false;
      passage(p.ids, voice_vector(voice, p.english), sink);
    }
  }

  std::vector<float> synthesize(const std::string& text, const std::string& voice = "hai_dang") {
    std::vector<float> out;
    stream(text, voice, [&](const float* x, size_t n) { out.insert(out.end(), x, x + n); });
    return out;
  }

 private:
  struct State {
    std::string name, next;
    std::vector<int64_t> shape;
    ONNXTensorElementDataType type;
  };

  std::vector<float>& voice_vector(const std::string& name, bool english) {
    auto& v = voices_[{name, english}];
    if (v.empty()) {
      auto floats = [](const fs::path& p) {
        const std::string b = read_file(p);
        std::vector<float> x(b.size() / sizeof(float));
        std::copy_n(b.data(), x.size() * sizeof(float), reinterpret_cast<char*>(x.data()));
        return x;
      };
      v = floats(dir_ / "voices" / (name + ".bin"));
      if (english) {  // the same timbre with another rhythm: the first part is replaced
        const auto e = floats(dir_ / "voices/en" / (name + ".bin"));
        std::copy(e.begin(), e.end(), v.begin());
      }
    }
    return v;
  }

  void passage(std::vector<int64_t> ids, std::vector<float>& voice, const Sink& sink) {
    const int64_t n = static_cast<int64_t>(ids.size()), dim = static_cast<int64_t>(voice.size());
    // The rhythm network reads the whole passage once
    const char *rin[] = {"phonemes", "voice_vec"}, *rout[] = {"hint", "log_dur"};
    Ort::Value r[] = {tensor(ids.data(), n, {1, n}), tensor(voice.data(), dim, {1, dim})};
    auto text = rhythm_.Run({}, rin, r, 2, rout, 2);
    float *hint = text[0].GetTensorMutableData<float>(), *dur = text[1].GetTensorMutableData<float>();
    const int64_t width = text[0].GetTensorTypeAndShapeInfo().GetShape()[2];

    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<Ort::Value> state;
    std::vector<const char*> in = {"phoneme_chunk", "voice_vec", "commit_len", "hint", "log_dur"}, out = {"audio_chunk"};
    for (const auto& s : states_) {
      Ort::Value v = Ort::Value::CreateTensor(alloc, s.shape.data(), s.shape.size(), s.type);
      const auto count = v.GetTensorTypeAndShapeInfo().GetElementCount();
      if (s.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) std::fill_n(v.GetTensorMutableData<int64_t>(), count, 0);
      else std::fill_n(v.GetTensorMutableData<float>(), count, 0.f);
      state.push_back(std::move(v));
      in.push_back(s.name.c_str());
      out.push_back(s.next.c_str());
    }

    // Pieces of 2, 10, 18... phonemes: the first sound comes early, the rest goes fast
    for (int64_t pos = 0, chunk = 2; pos < n; chunk += 8) {
      int64_t commit = std::min(chunk, n - pos);
      const int64_t w = std::min(n - pos, commit + 160);
      std::vector<Ort::Value> x;
      x.push_back(tensor(ids.data() + pos, w, {1, w}));
      x.push_back(tensor(voice.data(), dim, {1, dim}));
      x.push_back(tensor(&commit, 1, {1}));
      x.push_back(tensor(hint + pos * width, w * width, {1, w, width}));
      x.push_back(tensor(dur + pos, w, {1, w}));
      for (auto& s : state) x.push_back(std::move(s));
      auto y = main_.Run({}, in.data(), x.data(), x.size(), out.data(), out.size());
      sink(y[0].GetTensorData<float>(), y[0].GetTensorTypeAndShapeInfo().GetElementCount());
      for (size_t i = 0; i < state.size(); i++) state[i] = std::move(y[i + 1]);
      pos += commit;
    }
  }

  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "viettiny"};
  fs::path dir_;
  Ort::Session main_, rhythm_;
  TextReader reader_;
  std::vector<State> states_;
  std::map<std::pair<std::string, bool>, std::vector<float>> voices_;
};
}  // namespace viettiny
