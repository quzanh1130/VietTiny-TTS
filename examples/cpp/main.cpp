// viettiny "Xin chào các bạn!" out.wav [voice] [threads]
// viettiny --bench [threads]
#include <chrono>
#include <cstdio>

#include "viettiny.hpp"

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static void write_wav(const std::string& path, const std::vector<float>& a) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  auto u32 = [&](uint32_t x) { f.write(reinterpret_cast<char*>(&x), 4); };
  auto u16 = [&](uint16_t x) { f.write(reinterpret_cast<char*>(&x), 2); };
  const uint32_t bytes = static_cast<uint32_t>(a.size() * 2), rate = viettiny::kSampleRate;
  f << "RIFF", u32(36 + bytes), f << "WAVEfmt ", u32(16), u16(1), u16(1), u32(rate), u32(rate * 2), u16(2), u16(16), f << "data", u32(bytes);
  for (float x : a) u16(static_cast<uint16_t>(static_cast<int16_t>(std::clamp(x, -1.f, 1.f) * 32767)));
}

static double median(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  return x[x.size() / 2];
}

int main(int argc, char** argv) try {
  if (argc < 2) return std::puts("viettiny \"text\" out.wav [voice] [threads]\nviettiny --bench [threads]"), 1;
  const bool bench = std::string(argv[1]) == "--bench";
  const int threads = argc > (bench ? 2 : 4) ? std::stoi(argv[bench ? 2 : 4]) : 0;
  auto t = Clock::now();
  viettiny::VietTiny tts(REPO, threads);
  const double load = ms(t);

  if (!bench) {
    t = Clock::now();
    const auto audio = tts.synthesize(argv[1], argc > 3 ? argv[3] : "hai_dang");
    const double took = ms(t);
    write_wav(argc > 2 ? argv[2] : "out.wav", audio);
    std::printf("%.2f s of audio in %.0f ms (models loaded in %.0f ms)\n", audio.size() / 24000.0, took, load);
    return 0;
  }
  std::istringstream lines(viettiny::read_file(std::string(REPO) + "/examples/native/bench.txt"));
  for (std::string line; std::getline(lines, line);) {
    std::vector<double> text, first, total;
    size_t samples = 0;
    for (int i = 0; i < 23; i++) {
      t = Clock::now();
      tts.read(line);
      const double a = ms(t);
      double b = 0;
      samples = 0;
      t = Clock::now();
      tts.stream(line, "hai_dang", [&](const float*, size_t n) { if (!samples) b = ms(t); samples += n; });
      const double c = ms(t);
      if (i > 2) text.push_back(a), first.push_back(b), total.push_back(c);
    }
    std::printf("{\"load\": %.1f, \"text\": %.2f, \"first\": %.2f, \"total\": %.2f, \"audio\": %.3f}\n", load, median(text), median(first), median(total), samples / 24000.0);
  }
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
