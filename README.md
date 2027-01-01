# VietTiny-TTS

**English** | [Tiếng Việt](README.vi.md)

A tiny Vietnamese and English text-to-speech model that runs offline on CPU.

[![Try it](https://img.shields.io/badge/▶_Try_it-d9480f?style=for-the-badge)](https://huggingface.co/spaces/anhnq1130/VietTiny-TTS)
[![Hear 30 voices](https://img.shields.io/badge/▶_Hear_30_voices-1d6b45?style=for-the-badge)](https://quzanh1130.github.io/VietTiny-TTS/)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-ffd21e?style=for-the-badge)](https://huggingface.co/anhnq1130/VietTiny-TTS)

- **Small:** 6.8M parameters, 7.1 MB quantized
- **Fast:** about 70x real time on CPU, with streaming output
- **Bilingual:** Vietnamese, English, and sentences that mix both
- **30 expressive voices** with Northern, Central, and Southern Vietnamese accents
- **Runs anywhere:** in Python or directly in the browser, with no internet connection or GPU needed

https://github.com/user-attachments/assets/9f560e2d-ad6e-49a9-9b32-17b46bb3d527

### Built with VietTiny-TTS

- **[ReadSpeech](https://chromewebstore.google.com/detail/readspeech/fphaknnfkgaaabmgphoggnhfpbcljoib)**: a Chrome extension that turns web novels and articles into audiobooks and dubs YouTube videos in Vietnamese. VietTiny-TTS is its default voice and runs on the user's device.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/quzanh1130/VietTiny-TTS.git
cd VietTiny-TTS
pip install -r requirements-vi.txt
python data/vi/say.py "Xin chào, hôm nay bạn thế nào?" hello.wav hai_dang
```

```python
import sys
sys.path.insert(0, "data/vi")
from say import VietTiny

tts = VietTiny()
audio = tts.synthesize("Xin chào các bạn!", voice="truc_ly")  # float32, mono, 24 kHz

for chunk in tts.stream("Audio starts playing right away.", voice="hai_dang"):
    ...
```

Run it in the browser:

```bash
cp web/* models/viettiny/
python -m http.server 8000 --directory models/viettiny  # open http://localhost:8000
```

Sample code for C++, Rust, WebAssembly, WebGPU, Node.js, and sherpa-onnx: [INTEGRATION.md](docs/INTEGRATION.md) (in Vietnamese).

The unquantized model and PyTorch checkpoint are on [Hugging Face](https://huggingface.co/anhnq1130/VietTiny-TTS).

## Voices

| Voice | ID | Gender | Accent | Samples |
|---|---|---|---|---|
| Trúc Ly | `truc_ly` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/truc_ly_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_truc_ly.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/truc_ly_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/truc_ly_3.mp3) |
| Ngọc Huyền | `ngoc_huyen` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_huyen_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_ngoc_huyen.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_huyen_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_huyen_3.mp3) |
| Hải Đăng | `hai_dang` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hai_dang_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_hai_dang.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hai_dang_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hai_dang_3.mp3) |
| Adam bựa | `adam_bua` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/adam_bua_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_adam_bua.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/adam_bua_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/adam_bua_3.mp3) |
| Thiện Minh | `thien_minh` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_minh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thien_minh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_minh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_minh_3.mp3) |
| Mai Anh | `mai_anh` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/mai_anh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_mai_anh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/mai_anh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/mai_anh_3.mp3) |
| Thiền Tâm Đức | `thien_tam_duc` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_tam_duc_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thien_tam_duc.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_tam_duc_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_tam_duc_3.mp3) |
| Minh Đức | `minh_duc` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_duc_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_minh_duc.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_duc_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_duc_3.mp3) |
| Phạm Tuyên | `pham_tuyen` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/pham_tuyen_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_pham_tuyen.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/pham_tuyen_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/pham_tuyen_3.mp3) |
| Xuân Vĩnh | `xuan_vinh` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/xuan_vinh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_xuan_vinh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/xuan_vinh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/xuan_vinh_3.mp3) |
| Thanh Bình | `thanh_binh` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thanh_binh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thanh_binh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thanh_binh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thanh_binh_3.mp3) |
| Ngọc Linh | `ngoc_linh` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_linh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_ngoc_linh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_linh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_linh_3.mp3) |
| Đoan Trang | `doan_trang` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/doan_trang_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_doan_trang.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/doan_trang_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/doan_trang_3.mp3) |
| Quỳnh Anh | `quynh_anh` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quynh_anh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_quynh_anh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quynh_anh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quynh_anh_3.mp3) |
| Quốc Tuấn | `quoc_tuan` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quoc_tuan_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_quoc_tuan.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quoc_tuan_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quoc_tuan_3.mp3) |
| An Nhiên | `an_nhien` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/an_nhien_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_an_nhien.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/an_nhien_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/an_nhien_3.mp3) |
| Nhật Minh | `nhat_minh` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/nhat_minh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_nhat_minh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/nhat_minh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/nhat_minh_3.mp3) |
| Hoàng Long | `hoang_long` | Male | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hoang_long_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_hoang_long.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hoang_long_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hoang_long_3.mp3) |
| Bảo Ngọc | `bao_ngoc` | Female | Northern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/bao_ngoc_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_bao_ngoc.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/bao_ngoc_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/bao_ngoc_3.mp3) |
| Quang Sơn | `quang_son` | Male | Central | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quang_son_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_quang_son.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quang_son_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quang_son_3.mp3) |
| Ngọc Trân | `ngoc_tran` | Female | Central | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_tran_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_ngoc_tran.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_tran_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_tran_3.mp3) |
| Thái Sơn | `thai_son` | Male | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thai_son_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thai_son.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thai_son_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thai_son_3.mp3) |
| Thục Đoan | `thuc_doan` | Female | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuc_doan_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thuc_doan.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuc_doan_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuc_doan_3.mp3) |
| Thùy Dung | `thuy_dung` | Female | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuy_dung_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thuy_dung.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuy_dung_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuy_dung_3.mp3) |
| Minh Triết | `minh_triet` | Male | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_triet_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_minh_triet.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_triet_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_triet_3.mp3) |
| Mỹ Duyên | `my_duyen` | Female | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/my_duyen_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_my_duyen.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/my_duyen_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/my_duyen_3.mp3) |
| Đức Trí | `duc_tri` | Male | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/duc_tri_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_duc_tri.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/duc_tri_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/duc_tri_3.mp3) |
| Kim Thanh | `kim_thanh` | Female | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/kim_thanh_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_kim_thanh.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/kim_thanh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/kim_thanh_3.mp3) |
| Tường Vy | `tuong_vy` | Female | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuong_vy_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_tuong_vy.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuong_vy_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuong_vy_3.mp3) |
| Tuấn Kiệt | `tuan_kiet` | Male | Southern | [Intro](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuan_kiet_1.mp3) · [Story](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_tuan_kiet.mp3) · [Vietnamese–English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuan_kiet_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuan_kiet_3.mp3) |

## Benchmark

Word error rate (WER) when a speech recognizer transcribes the audio. Lower is better.

### Vietnamese and English

All 10 models on the [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) with scores in both languages, plus several Vietnamese models.

| Model | Parameters | Vietnamese | English | [ZeroBench](https://huggingface.co/datasets/zeroweight-ai/ZeroBench-TTS) (vi) |
|---|---:|---:|---:|---:|
| OmniVoice | 810M | **1.12%** | 3.94% | 4.13% |
| OmniVoice Vietnamese | 810M | 1.21% | – | – |
| **VietTiny-TTS v0.7** | **6.8M** | 1.35% | 1.74% | 1.08% |
| VieNeu-TTS v3 Nano | 48M | 1.57% | – | – |
| Scyllasband | 160M | 1.61% | 2.75% | – |
| VieNeu-TTS v3 Turbo | 130M | 1.62% | – | – |
| Pokka | 421M | 1.98% | **1.44%** | – |
| Fish Audio Drama 3 | 35.0B | 2.34% | 3.23% | – |
| Higgs TTS 3 | 4.7B | 2.86% | 3.31% | – |
| Magpie TTS | 310M | 3.54% | 8.67% | – |
| VoxCPM2 | 2.4B | 3.56% | 5.27% | – |
| SeamlessM4T v2 | 1.7B | 9.13% | 5.56% | – |
| Audio8 TTS | 940M | 21.02% | 3.41% | – |
| Supertonic 3 | 100M | 23.62% | 3.61% | – |
| ZeroTTS | – | – | – | **1.03%** |
| viXTTS | – | – | – | 18.40% |

### English

The top five and other well-known models, out of 57. [Full list](docs/BENCHMARK.md)

| Rank | Model | Parameters | WER |
|---:|---|---:|---:|
| 1 | NeuTTS Mini | 47M | **1.07%** |
| 2 | Tiny-Voca | 4.5M | 1.10% |
| 3 | Micro-Voca | 2.3M | 1.11% |
| 4 | Pokka | 421M | 1.44% |
| 5 | Pokka Mini | 120M | 1.50% |
| ~11 | **VietTiny-TTS v0.7** | **6.8M** | 1.74% |
| 12 | Kokoro | 82M | 1.84% |
| 22 | IndexTTS 2.5 | 1.7B | 2.72% |
| 27 | Qwen3-TTS | 1.9B | 2.87% |
| 29 | Pocket TTS | 100M | 3.17% |
| 38 | Supertonic 3 | 100M | 3.61% |
| 41 | CosyVoice 3 | – | 3.68% |
| 43 | Chatterbox | 800M | 3.75% |
| 48 | Voxtral TTS | 4.0B | 3.96% |

### Lightweight models

On FLEURS and VIVOS sentences:

| Model | Size | Vietnamese | English | CPU speed |
|---|---:|---:|---:|---:|
| **VietTiny-TTS v0.7** | **7.1 MB** | 4.0% | 2.8% | **~70x** |
| VieNeu-TTS v3 Turbo | 336 MB | 4.5% | 6.6% | – |
| VieNeu-TTS Nano | 282 MB | **3.5%** | 11.7% | 6.7x |
| Piper | 63 MB | 5.7% | 2.6% | 34x |
| MMS-TTS | 145 MB | 9.9% | 6.6% | 4.8x |
| Supertonic 3 | 398 MB | 11.8% | 2.4% | 4.3x |
| Kokoro 82M | 326 MB | – | **2.0–2.6%** | – |

- VietTiny scores are self-measured on the quantized model and have not been officially evaluated by the leaderboard. Leaderboard columns use the default voice, Hải Đăng; the others average all 30 voices.
- The English score was measured after fixing how numbers and symbols are read, based on errors found in the leaderboard's Gradium set. Before the fix (v0.6) it was 2.22%, around rank 18.
- Leaderboard data is from December 29, 2026 (v1.12.0).
- On ZeroBench, the other models clone reference voices, while VietTiny uses its built-in voices.

Method and per-voice results: [BENCHMARK.md](docs/BENCHMARK.md) (in Vietnamese).

## Speed by runtime

Measured with v0.6.1; v0.7 is up to about 10% slower.

**Desktop** (Intel Core i5-14400F, RTX 4060 Ti)

| Runtime | First audio | 14 s of speech | Speed vs. real time |
|---|---:|---:|---:|
| Python, 4 threads | 10 ms | 161 ms | 87x |
| C++, 4 threads | 11 ms | 163 ms | 86x |
| Rust, 4 threads | 11 ms | 164 ms | 85x |
| Node.js, 2 threads | 10 ms | 206 ms | 68x |
| sherpa-onnx, 4 threads | 54 ms | 127 ms | **106x** |
| WebAssembly, 1 thread | 27 ms | 752 ms | 19x |
| WebAssembly, 4 threads | 14 ms | 310 ms | 45x |
| WebGPU | 152 ms | 528 ms | 27x |
| CUDA | 11 ms | 106 ms | **133x** |

**Android tablet** (Snapdragon 685 CPU, 4 GB RAM)

| Runtime | First audio | 14 s of speech | Speed vs. real time |
|---|---:|---:|---:|
| C++, 1 thread | 76 ms | 2.15 s | 6.5x |
| C++, 2 threads | 64 ms | 1.38 s | **10x** |
| WebAssembly, 1 thread | 190 ms | 5.75 s | 2.4x |
| WebAssembly, 4 threads | 95 ms | 2.91 s | 4.8x |

WebAssembly and WebGPU were measured in Chrome. First audio was measured on a 6-second passage. Sample code and method: [INTEGRATION.md](docs/INTEGRATION.md) (in Vietnamese).

## Training

Architecture, data, and training steps: [TRAINING.md](docs/TRAINING.md) (in Vietnamese).

## Limitations

- Foreign names and rare English words may be mispronounced.
- Voice cloning and speaking-style control are not supported.

Please do not use this model to impersonate others, and disclose that the audio is AI-generated when you publish it.

## Credits

Built on [Chotu-TTS v0.3](https://github.com/KingNish24/chotu-tts). Training data was generated with [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS), [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), and [Bambu Breeze](https://huggingface.co/Achilles822/bambu-breeze). The pronunciation dictionary comes from [sea-g2p](https://pypi.org/project/sea-g2p/). Full list: [NOTICE](NOTICE).

## License

[Apache 2.0](LICENSE)
