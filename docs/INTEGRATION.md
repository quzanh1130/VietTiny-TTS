# Tích hợp VietTiny-TTS

Code mẫu cho từng nền tảng và tốc độ đo được. Mọi mẫu đều đọc cùng văn bản ra cùng một chuỗi âm vị.

## Chọn cách chạy

| Bạn cần | Nên dùng |
|---|---|
| Máy chủ, script | Python |
| Ứng dụng máy tính, thiết bị nhúng Linux | C++ hoặc Rust |
| Ứng dụng Android | C++, 2 luồng |
| Web, không cần máy chủ | WebAssembly |
| Ứng dụng đã dùng sherpa-onnx | sherpa-onnx |

Model đủ nhỏ để CPU chạy nhanh, thường không cần GPU. Trong trình duyệt, WebGPU chỉ hơn WebAssembly một luồng khi đọc đoạn dài, thua WebAssembly 4 luồng, và ra tiếng đầu tiên trễ hơn.

## Tốc độ

Các số dưới đây đo với bản v0.6.1. Chạy xen kẽ hai bản trên cùng máy thì v0.7 chậm hơn không quá khoảng 10%.

| Cách chạy | Model | Luồng | Tải model | Tiếng đầu tiên | Đọc 14 giây | So với thời gian thực |
|---|---|---:|---:|---:|---:|---:|
| Python | int8 | 1 | 0,7 s | 11 ms | 266 ms | 53x |
| Python | int8 | 4 | 0,7 s | 10 ms | 161 ms | 87x |
| C++ | int8 | 1 | 0,4 s | 12 ms | 272 ms | 51x |
| C++ | int8 | 4 | 0,3 s | 11 ms | 163 ms | 86x |
| Rust | int8 | 1 | 0,4 s | 12 ms | 271 ms | 52x |
| Rust | int8 | 4 | 0,3 s | 11 ms | 164 ms | 85x |
| Node.js | int8 | 1 | 0,8 s | 12 ms | 270 ms | 52x |
| Node.js | int8 | 2 | 0,8 s | 10 ms | 206 ms | 68x |
| sherpa-onnx | int8 | 1 | 0,8 s | 119 ms | 260 ms | 52x |
| sherpa-onnx | int8 | 4 | 0,8 s | 54 ms | 127 ms | 106x |
| WebAssembly (Chrome) | int8 | 1 | 1,1 s | 27 ms | 752 ms | 19x |
| WebAssembly (Chrome) | int8 | 4 | 1,2 s | 14 ms | 310 ms | 45x |
| WebGPU (Chrome) | fp32 | GPU | 2,2 s | 152 ms | 528 ms | 27x |
| CUDA (Python) | fp32 | GPU | 0,6 s | 11 ms | 106 ms | 133x |

Đo trên Intel Core i5-14400F, RTX 4060 Ti, Ubuntu 22.04, trung vị của 20 lần sau 3 lần chạy nháp, giọng `hai_dang`. "Tiếng đầu tiên" đo với đoạn 6 giây. Thời gian tải lấy file từ ổ đĩa, không tính tải qua mạng. sherpa-onnx đọc xong cả câu mới trả tiếng, nên tiếng đầu tiên trễ hơn. Lần đọc đầu trong trình duyệt chậm hơn, từ 0,5 đến 1,1 giây với đoạn 14 giây.

Một luồng trên nhân tiết kiệm điện (E-core) của máy này đạt 21x. Chưa đo trên macOS, iOS và Windows.

Đo trên máy của bạn: chạy mẫu Python, C++, Rust, Node.js với `--bench` (Python: `python examples/bench.py [số luồng] [int8|fp32] [cpu|cuda]`).

### CPU và GPU trong trình duyệt

| | CPU, 1 luồng | CPU, 4 luồng | GPU, từng khúc | GPU, cả đoạn một lần |
|---|---:|---:|---:|---:|
| Tải model | 1,1 s | 1,2 s | 2,2 s | 2,2 s |
| Tiếng đầu tiên (đoạn 6 giây) | 27 ms | **14 ms** | 152 ms | 169 ms |
| Đọc xong đoạn 1 giây | 63 ms | **35 ms** | 144 ms | 145 ms |
| Đọc xong đoạn 6 giây | 327 ms | **140 ms** | 292 ms | 169 ms |
| Đọc xong đoạn 14 giây | 752 ms | **310 ms** | 528 ms | 358 ms |

CPU là WebAssembly với bản int8, GPU là WebGPU với bản fp32. Đo trong Chrome trên cùng máy Linux ở trên; bản GPU là trung vị của 7 lần. Hệ điều hành và card khác có thể cho kết quả khác. "Từng khúc" là `first: 40, grow: 80`, "cả đoạn một lần" là `first: 9999`.

### Máy tính bảng Android

Xiaomi 2603ARP14G, Snapdragon 685 (SM6225), RAM 4 GB, Android 16. Bảng này đo với bản v0.6.1.

| Cách chạy | Model | Luồng | Tiếng đầu tiên | Đọc 14 giây | So với thời gian thực |
|---|---|---:|---:|---:|---:|
| C++ | int8 | 1 | 76 ms | 2,15 s | 6,5x |
| **C++** | **int8** | **2** | **64 ms** | **1,38 s** | **10x** |
| C++ | int8 | 4 | 59–78 ms | 1,39–1,46 s | 10x |
| C++ | int8 | 8 | 92 ms | 1,81 s | 7,7x |
| C++ | fp32 | 1 | 86 ms | 2,82 s | 5,0x |
| C++ | fp32 | 2 | 70 ms | 1,76 s | 8,0x |
| C++, XNNPACK | fp32 | 1 | 87 ms | 2,90 s | 4,8x |
| WebAssembly (Chrome) | int8 | 1 | 190 ms | 5,75 s | 2,4x |
| WebAssembly (Chrome) | int8 | 4 | 95 ms | 2,91 s | 4,8x |
| WebGPU (Chrome) | fp32 | GPU | | | tiếng hỏng |

Trung vị của 5 đến 20 lần sau 3 lần chạy nháp, "tiếng đầu tiên" đo với đoạn 6 giây. Tải model mất 1,3 đến 9 giây tùy lúc máy bận. XNNPACK không nhanh hơn khi tăng luồng. WebGPU trên GPU Adreno 610 không báo lỗi nhưng cho ra tiếng hỏng, nên trang mẫu đọc thử một câu rồi tự chuyển sang CPU.

Phần nặng nhất của vocoder (8 khối ConvNeXt và lớp ra), lượt nhanh nhất:

| | 1 luồng | 2 luồng | 4 luồng |
|---|---:|---:|---:|
| ONNX Runtime, int8 | 81 ms | 45 ms | 27 ms |
| ONNX Runtime, fp32 | 129 ms | 71 ms | 43 ms |
| XNNPACK, fp32 | 128 ms | 128 ms | 128 ms |
| ncnn, fp32 | 130 ms | 79 ms | 56 ms |

## Python

```bash
pip install -r requirements-vi.txt
python data/vi/say.py "Xin chào các bạn!" out.wav hai_dang
```

## C++

Cần CMake 3.24, trình biên dịch C++17 và zlib. CMake tự tải ONNX Runtime và QuickJS.

```bash
cmake -B build examples/cpp && cmake --build build -j
./build/viettiny "Xin chào các bạn!" out.wav hai_dang
```

```cpp
#include "viettiny.hpp"

viettiny::VietTiny tts("đường/dẫn/VietTiny-TTS", 4);
tts.stream("Đọc tới đâu, phát tới đó.", "hai_dang", [](const float* audio, size_t n) { /* 24 kHz, mono */ });
```

### Android

Dùng lại nguyên mẫu C++, build bằng NDK (đã thử với r27c, arm64):

```bash
curl -L -o ort.aar https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.32.0/onnxruntime-android-1.32.0.aar
curl -L -o quickjs.zip https://github.com/quickjs-ng/quickjs/releases/download/v0.19.0/quickjs-amalgam.zip
unzip -q ort.aar -d ort && unzip -q quickjs.zip -d quickjs
CC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android26-clang
$CC -O2 -D_GNU_SOURCE -c quickjs/quickjs-amalgam.c -o quickjs.o
$CC++ -std=c++17 -O2 -DREPO='"."' -Iort/headers -Iquickjs examples/cpp/main.cpp quickjs.o \
  -Lort/jni/arm64-v8a -lonnxruntime -lz -static-libstdc++ -o viettiny
```

Chép `viettiny`, `libonnxruntime.so`, `web/`, `models/viettiny/` và `examples/native/` sang máy, giữ nguyên cấu trúc thư mục, rồi chạy:

```bash
adb shell 'cd /data/local/tmp/viettiny && LD_LIBRARY_PATH=. ./viettiny "Xin chào các bạn!" out.wav hai_dang 2'
```

## Rust

```bash
cd examples/rust
cargo run --release -- "Xin chào các bạn!" out.wav hai_dang
```

```rust
let mut tts = viettiny::VietTiny::new("đường/dẫn/VietTiny-TTS", 4)?;
tts.stream("Đọc tới đâu, phát tới đó.", "hai_dang", |audio| { /* &[f32], 24 kHz, mono */ })?;
```

Trên Linux, bản mặc định cần glibc 2.38 (Ubuntu 24.04) trở lên. Máy cũ hơn thì tải [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) rồi chạy:

```bash
ORT_DYLIB_PATH=/đường/dẫn/libonnxruntime.so cargo run --release --no-default-features --features dynamic -- "Xin chào!" out.wav
```

## Trình duyệt: WebAssembly và WebGPU

```bash
python -m http.server 8000   # mở http://localhost:8000/examples/browser/
```

```js
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { VietTiny } from "./tts.js"; // cùng thư mục với g2p.js

const tts = await VietTiny.load(ort, { base: "./models/" });
for await (const audio of tts.stream("Xin chào các bạn!", "hai_dang")) { /* Float32Array, 24 kHz */ }
```

- **Nhiều luồng:** trang phải có hai header `Cross-Origin-Opener-Policy: same-origin` và `Cross-Origin-Embedder-Policy: require-corp`. Thiếu thì chạy một luồng. [Tài liệu ONNX Runtime](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)
- **WebGPU:** dùng `ort.webgpu.min.mjs` với `{ providers: ["webgpu"], model: "viettiny_fp32.onnx", first: 40, grow: 80 }`. Bản int8 chạy trên WebGPU chậm hơn bản fp32. Một số GPU điện thoại cho ra tiếng hỏng mà không báo lỗi: đọc thử một câu trước như trong [trang mẫu](../examples/browser/index.html).

## Node.js

```bash
cd examples/node && npm install
node say.mjs "Xin chào các bạn!" out.wav hai_dang
```

## sherpa-onnx

Cần sherpa-onnx 2.0.4 trở lên. Model và 30 giọng được gộp sẵn thành một file 7,2 MB.

```bash
pip install "sherpa-onnx>=2.0.4" -r requirements-vi.txt
hf download anhnq1130/VietTiny-TTS --include "sherpa-onnx/*" --local-dir viettiny-sherpa
python examples/sherpa-onnx/say.py viettiny-sherpa/sherpa-onnx "Xin chào các bạn!" out.wav hai_dang
```

Tự gộp lại từ model gốc: `pip install onnx && python data/vi/export_sherpa.py viettiny-sherpa`.

Mẫu này dùng bộ đọc chữ của VietTiny rồi đưa âm vị cho sherpa-onnx. Nếu chỉ dùng `lexicon.txt` đi kèm, sherpa-onnx không tự đọc được số, ngày tháng, ký hiệu và từ lạ.
