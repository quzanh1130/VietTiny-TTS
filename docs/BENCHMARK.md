# Benchmark

Mọi số của VietTiny là tự đo trên bản nén đang phát hành (`viettiny_int8.onnx`), văn bản đưa vào nguyên gốc. Các bảng đo đọc đúng chữ, không đo ngữ điệu. Tỉ lệ sai càng thấp càng tốt.

## Open TTS Leaderboard, tiếng Việt

249 câu, máy nghe Qwen3-ASR 1.7B, code chấm của [leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard).

| Giọng | v0.5 | v0.6.1 | v0.7 |
|---|---:|---:|---:|
| Ngọc Huyền | 1,12% | 1,29% | 1,23% |
| Hải Đăng | 1,17% | 1,32% | 1,35% |
| Nhật Minh | – | – | 1,46% |

Số của model khác lấy từ bảng xếp hạng ngày 23/12/2026. Để kiểm chứng, VieNeu v3 Turbo chạy qua cùng quy trình cho 1,56%, so với 1,62% trên bảng.

## Open TTS Leaderboard, tiếng Anh

2.241 câu của 5 bộ Seed-TTS, CV3-Eval, MiniMax, ZTTS2-Mini và Gradium. Điểm chung là trung bình 5 bộ, cùng máy nghe và code chấm như trên.

| Giọng | Seed-TTS | CV3 | MiniMax | ZTTS2 | Gradium | Trung bình |
|---|---:|---:|---:|---:|---:|---:|
| Hải Đăng | 1,47% | 1,80% | 0,53% | 1,24% | 3,65% | 1,74% |
| Hải Đăng, v0.6.1 | 1,06% | 1,45% | 0,32% | 1,40% | 3,27% | 1,50% |
| Ngọc Huyền | 1,28% | 1,57% | 0,58% | 1,49% | 3,55% | 1,69% |
| Ngọc Huyền, v0.6.1 | 0,98% | 1,38% | 0,32% | 1,32% | 3,09% | 1,42% |
| Nhật Minh | 1,50% | 1,94% | 0,79% | 1,98% | 3,80% | 2,00% |
| Kokoro (af_heart), tự chạy lại | 0,79% | 1,04% | 0,21% | 0,58% | 6,76% | 1,88% |

- **Kiểm chứng:** Kokoro qua cùng quy trình cho 1,88%, so với 1,84% trên bảng xếp hạng ngày 23/12/2026.
- **Câu trùng data huấn luyện:** 148 câu của CV3 và ZTTS2 trùng hoặc gần giống câu đã dùng để train. Bỏ các câu này, Hải Đăng được 1,81%, Ngọc Huyền 1,79%, Nhật Minh 2,09%, Kokoro 1,89%.
- **Đã sửa theo lỗi của Gradium:** v0.6.1 sửa cách đọc số, ngày giờ, mã, ký hiệu và viết tắt sau khi xem lỗi ở bộ này, nên điểm Gradium và điểm trung bình có lợi cho VietTiny. Trước khi sửa (v0.6), Hải Đăng được 6,89% ở Gradium và 2,22% trung bình; Ngọc Huyền 7,61% và 2,32%. Bốn bộ còn lại không đổi.

## Bảng xếp hạng đầy đủ

[Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) v1.12.0, ngày 29/12/2026, giọng có sẵn. Số của VietTiny là tự đo, chưa được chấm chính thức.

<details><summary>Tiếng Anh, 57 model</summary>

| Hạng | Model | Tham số | WER |
|---:|---|---:|---:|
| 1 | [neuphonic/neutts-mini-1](https://huggingface.co/neuphonic/neutts-mini-1) | 47M | 1,07% |
| 2 | [oddadmix/tiny-voca-english](https://huggingface.co/oddadmix/tiny-voca-english) | 4,5M | 1,10% |
| 3 | [oddadmix/micro-voca-english](https://huggingface.co/oddadmix/micro-voca-english) | 2,3M | 1,11% |
| 4 | [bgub/pokka](https://huggingface.co/bgub/pokka) | 421M | 1,44% |
| 5 | [bgub/pokka (Mini)](https://huggingface.co/bgub/pokka) | 120M | 1,50% |
| 6 | [software-mansion/Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS) | 297M | 1,59% |
| 7 | [N0t-Harshil/BHOLE](https://huggingface.co/N0t-Harshil/BHOLE) | 5,8M | 1,61% |
| 8 | [gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en) | 41M | 1,66% |
| 9 | [gradium/phonon-13.3m-en](https://huggingface.co/gradium/phonon-13.3m-en) | 16M | 1,66% |
| 10 | [ConwayResearch/Underdog-Woof](https://huggingface.co/ConwayResearch/Underdog-Woof) | 38M | 1,67% |
| ~11 | **VietTiny-TTS v0.7** | **6,8M** | **1,74%** |
| 11 | [gradium/phonon-40m-en](https://huggingface.co/gradium/phonon-40m-en) | 50M | 1,75% |
| 12 | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | 80M | 1,84% |
| 13 | [sahilmahendrakar/Paradee-8M-v1.3](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3) | 8,0M | 1,93% |
| 14 | [gradium/phonon-6.8m-en](https://huggingface.co/gradium/phonon-6.8m-en) | 9,5M | 1,95% |
| 15 | [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) | 2,0B | 2,12% |
| 16 | [drmhse/nano-edge-tts-standalone](https://huggingface.co/drmhse/nano-edge-tts-standalone) | 3,3M | 2,19% |
| 17 | [n4ze3m/tiny-voca (M2)](https://huggingface.co/n4ze3m/tiny-voca) | 4,5M | 2,20% |
| ~18 | **VietTiny-TTS v0.6, trước khi sửa cách đọc** | **5,8M** | **2,22%** |
| 18 | [n4ze3m/tiny-voca (F2)](https://huggingface.co/n4ze3m/tiny-voca) | 4,5M | 2,23% |
| 19 | [shadow-line/stealth-tts](https://huggingface.co/shadow-line/stealth-tts) | 0,1M | 2,37% |
| 20 | [karlhajal/neural-concat-tts](https://huggingface.co/karlhajal/neural-concat-tts) | 20M | 2,43% |
| 21 | [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) | 800M | 2,48% |
| 22 | [IndexTeam/IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5) | 1,7B | 2,72% |
| 23 | [spybyscript/scyllasband](https://huggingface.co/spybyscript/scyllasband) | 160M | 2,75% |
| 24 | [BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) | 3,5B | 2,79% |
| 25 | [jordand/echo-tts-base](https://huggingface.co/jordand/echo-tts-base) | 2,8B | 2,83% |
| 26 | [lion-ai/wilga](https://huggingface.co/lion-ai/wilga) | 6,0M | 2,86% |
| 27 | [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | 1,9B | 2,87% |
| 28 | [inclusionAI/Ming-3.0-tts-0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) | 1,5B | 3,10% |
| 29 | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) | 100M | 3,17% |
| 30 | [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3) | 35,0B | 3,23% |
| 31 | [owensong/Inflect-Mini-v3](https://huggingface.co/owensong/Inflect-Mini-v3) | 34M | 3,29% |
| 32 | [bosonai/higgs-tts-3-4b](https://huggingface.co/bosonai/higgs-tts-3-4b) | 4,7B | 3,31% |
| 33 | [ampixa/sanoTTS (heart)](https://huggingface.co/ampixa/sanoTTS) | 2,3M | 3,35% |
| 34 | [Edge0/Audio8-TTS-Realistic-0.6b](https://huggingface.co/Edge0/Audio8-TTS-Realistic-0.6b) | 940M | 3,41% |
| 35 | [ampixa/sanoTTS (heart-nano)](https://huggingface.co/ampixa/sanoTTS) | 0,1M | 3,42% |
| 36 | [microsoft/VibeVoice-Realtime-0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B) | 1,4B | 3,53% |
| 37 | [WhissleAI/steer-tts-edge](https://huggingface.co/WhissleAI/steer-tts-edge) | 16M | 3,53% |
| 38 | [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3) | 100M | 3,61% |
| 39 | [WhissleAI/steer-tts](https://huggingface.co/WhissleAI/steer-tts) | 41M | 3,61% |
| 40 | [gradium/phonon-4.5m-en-9voices](https://huggingface.co/gradium/phonon-4.5m-en-9voices) | 7,2M | 3,66% |
| 41 | [FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (RL)](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | 110M | 3,68% |
| 42 | [Firoj112/pawp-tts-1.5m](https://huggingface.co/Firoj112/pawp-tts-1.5m) | 1,5M | 3,70% |
| 43 | [ResembleAI/chatterbox (ChatterboxTTS)](https://huggingface.co/ResembleAI/chatterbox) | 800M | 3,75% |
| 44 | [pujan888/kaji-tts](https://huggingface.co/pujan888/kaji-tts) | 1,2M | 3,78% |
| 45 | [OpenMOSS-Team/MOSS-TTS](https://huggingface.co/OpenMOSS-Team/MOSS-TTS) | 8,5B | 3,80% |
| 46 | [TEQUILA123/suxin-light](https://huggingface.co/TEQUILA123/suxin-light) | 29M | 3,92% |
| 47 | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | 810M | 3,94% |
| 48 | [mistralai/Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) | 4,0B | 3,96% |
| 49 | [empero-ai/PiVo-1.4M](https://huggingface.co/empero-ai/PiVo-1.4M) | 1,4M | 4,84% |
| 50 | [tencent/AuK](https://huggingface.co/tencent/AuK) | 1,5B | 5,07% |
| 51 | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 2,4B | 5,27% |
| 52 | [facebook/seamless-m4t-v2-large](https://huggingface.co/facebook/seamless-m4t-v2-large) | 1,7B | 5,56% |
| 53 | [LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) | 2,0B | 5,64% |
| 54 | [microsoft/speecht5_tts](https://huggingface.co/microsoft/speecht5_tts) | 140M | 8,13% |
| 55 | [vibevoice/VibeVoice-1.5B-hf](https://huggingface.co/vibevoice/VibeVoice-1.5B-hf) | 2,7B | 8,22% |
| 56 | [nvidia/magpie_tts_multilingual_357m](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) | 310M | 8,67% |
| 57 | [naklecha/caramel-2](https://huggingface.co/naklecha/caramel-2) | 1,1B | 11,26% |

</details>

<details><summary>Tiếng Việt, 15 model</summary>

| Hạng | Model | Tham số | WER |
|---:|---|---:|---:|
| 1 | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | 810M | 1,12% |
| 2 | [splendor1811/omnivoice-vietnamese](https://huggingface.co/splendor1811/omnivoice-vietnamese) | 810M | 1,21% |
| ~3 | **VietTiny-TTS v0.7** | **6,8M** | **1,35%** |
| 3 | [pnnbao-ump/VieNeu-TTS-v3-Nano](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Nano) | 48M | 1,57% |
| 4 | [spybyscript/scyllasband](https://huggingface.co/spybyscript/scyllasband) | 160M | 1,61% |
| 5 | [pnnbao-ump/VieNeu-TTS-v3-Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) | 130M | 1,62% |
| 6 | [bgub/pokka](https://huggingface.co/bgub/pokka) | 421M | 1,98% |
| 7 | [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3) | 35,0B | 2,34% |
| 8 | [kjanh/KhanhTTS-OmniVoice](https://huggingface.co/kjanh/KhanhTTS-OmniVoice) | 810M | 2,84% |
| 9 | [bosonai/higgs-tts-3-4b](https://huggingface.co/bosonai/higgs-tts-3-4b) | 4,7B | 2,86% |
| 10 | [nvidia/magpie_tts_multilingual_357m](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) | 310M | 3,54% |
| 11 | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 2,4B | 3,56% |
| 12 | [contextboxai/Kokoro-Vietnamese](https://huggingface.co/contextboxai/Kokoro-Vietnamese) | 80M | 3,68% |
| 13 | [facebook/seamless-m4t-v2-large](https://huggingface.co/facebook/seamless-m4t-v2-large) | 1,7B | 9,13% |
| 14 | [Edge0/Audio8-TTS-Realistic-0.6b](https://huggingface.co/Edge0/Audio8-TTS-Realistic-0.6b) | 940M | 21,02% |
| 15 | [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3) | 100M | 23,62% |

</details>

## ZeroBench

137 câu, gồm câu pha tiếng Anh, số, ngày tháng và viết tắt. Mỗi câu lấy kết quả tốt hơn giữa Whisper large-v3 và PhoWhisper large, theo code chấm của [ZeroBench](https://huggingface.co/datasets/zeroweight-ai/ZeroBench-TTS).

| VietTiny, trung bình các giọng | Tổng | Câu Việt | Pha tiếng Anh | Liên ngữ | Câu khó |
|---|---:|---:|---:|---:|---:|
| v0.5 (24 giọng) | 1,72% | 0,67% | 2,03% | 2,33% | 2,14% |
| v0.6.1 (24 giọng) | 1,01% | 0,22% | 1,55% | 1,11% | 1,22% |
| v0.7 (30 giọng) | 1,08% | 0,36% | 1,57% | 1,27% | 1,20% |

- 14/30 giọng đạt từ 1,03% trở xuống, là mức của ZeroTTS.
- Số của model khác do ZeroBench công bố. Các model đó nhái 59 giọng mẫu, còn VietTiny dùng giọng có sẵn, nên so sánh này có lợi cho VietTiny.

## Câu công khai FLEURS và VIVOS

- **Tiếng Việt:** 200 câu (100 FLEURS, 100 VIVOS), máy nghe [Gipformer 1.5](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt), tính theo âm tiết.
- **Tiếng Anh:** 100 câu FLEURS, máy nghe [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), tính theo từ.
- **UTMOS:** điểm chất âm do máy chấm, trên 60 câu tiếng Việt, càng cao càng tốt.
- Các câu không trùng data huấn luyện. Mỗi câu tính sai tối đa 100%. Tốc độ đo trên Intel i5-14400F, số của VietTiny đo ở v0.5; v0.7 là ước tính, vì chạy xen kẽ trên cùng máy thì chậm hơn khoảng 10%.

| Model | Dung lượng | Tiếng Việt | Tiếng Anh | UTMOS | Tốc độ |
|---|---:|---:|---:|---:|---:|
| **VietTiny-TTS v0.7** (30 giọng) | 7,1 MB | 4,0% | 2,8% | 2,76 | ~70x, CPU |
| VietTiny-TTS v0.6.1 (24 giọng) | 6,1 MB | 3,9% | 2,4% | 2,72 | 78x, CPU |
| VietTiny-TTS v0.5 (24 giọng) | 6,1 MB | 4,0% | 3,8% | 2,85 | 78x, CPU |
| VieNeu-TTS v3 Turbo (24 giọng) | 336 MB | 4,5% | 6,6% | 2,91 | – |
| VieNeu-TTS Nano (1 giọng) | 282 MB | 3,5% | 11,7% | 2,54 | 6,7x, CPU |
| Piper | 63 MB | 5,7% | 2,6% | 2,13 | 34x, CPU |
| VoxCPM2 (nhái giọng Hải Đăng) | 5 GB | 5,7% | – | 2,92 | 0,8x, GPU |
| sanoTTS vi-nano | ~0,2 MB | 5,9% | – | 1,84 | 194x, CPU |
| MMS-TTS | 145 MB | 9,9% | 6,6% | 2,66 | 4,8x, CPU |
| Supertonic 3 (F1) | 398 MB | 11,8% | 2,4% | 3,82 | 4,3x, CPU |
| Supertonic 3 (M1) | 398 MB | 21,5% | 2,1% | 3,57 | – |
| Kokoro 82M (2 giọng) | 326 MB | – | 2,0–2,6% | – | – |
| Chotu-TTS v0.3 (2 giọng) | 0,97 MB | – | 1,9–2,0% | – | – |

## Từng giọng

| Giọng | ZeroBench | Tiếng Việt | VieNeu Turbo | Tiếng Anh | VieNeu Turbo |
|---|---:|---:|---:|---:|---:|
| Trúc Ly | 0,94% | 3,8% | 3,4% | 2,8% | 5,2% |
| Ngọc Huyền | 1,22% | 3,7% | 3,5% | 2,5% | 5,3% |
| Hải Đăng | 0,86% | 3,8% | 3,7% | 2,5% | 5,0% |
| Adam bựa | 0,77% | 3,5% | 3,7% | 2,4% | 4,8% |
| Thiện Minh | 0,90% | 3,7% | 3,7% | 2,4% | 7,2% |
| Mai Anh | 1,16% | 3,7% | 3,7% | 2,4% | 6,0% |
| Thiền Tâm Đức | 0,92% | 4,0% | 5,5% | 2,7% | 4,3% |
| Minh Đức | 0,72% | 3,8% | 3,2% | 2,7% | 6,1% |
| Phạm Tuyên | 1,29% | 3,9% | 3,4% | 2,5% | 5,2% |
| Xuân Vĩnh | 0,87% | 3,6% | 4,5% | 2,5% | 6,4% |
| Thanh Bình | 1,72% | 4,3% | 4,6% | 2,4% | 4,6% |
| Ngọc Linh | 1,20% | 3,9% | 5,2% | 2,7% | 5,9% |
| Đoan Trang | 0,98% | 3,9% | 4,6% | 3,0% | 6,1% |
| Quỳnh Anh | 1,01% | 3,8% | 3,5% | 2,5% | 4,5% |
| Quốc Tuấn | 0,73% | 3,7% | 3,6% | 2,2% | 4,0% |
| An Nhiên | 1,30% | 4,1% | – | 3,3% | – |
| Nhật Minh | 0,56% | 3,7% | – | 2,7% | – |
| Hoàng Long | 1,17% | 4,3% | – | 3,2% | – |
| Bảo Ngọc | 1,31% | 3,8% | – | 3,0% | – |
| Quang Sơn | 1,27% | 4,4% | 6,7% | 3,8% | 10,9% |
| Ngọc Trân | 1,21% | 4,4% | 5,5% | 3,2% | 8,1% |
| Thái Sơn | 1,59% | 4,1% | 6,5% | 2,5% | 9,8% |
| Thục Đoan | 1,14% | 4,1% | 5,2% | 2,7% | 10,0% |
| Thùy Dung | 1,19% | 4,4% | 5,4% | 3,5% | 13,6% |
| Minh Triết | 1,03% | 4,5% | 5,6% | 3,4% | 13,2% |
| Mỹ Duyên | 0,61% | 4,1% | 4,9% | 3,0% | 5,0% |
| Đức Trí | 0,69% | 3,7% | 3,9% | 2,6% | 4,1% |
| Kim Thanh | 1,25% | 3,9% | 3,8% | 2,5% | 4,1% |
| Tường Vy | 1,62% | 4,1% | – | 2,6% | – |
| Tuấn Kiệt | 1,13% | 4,2% | – | 3,1% | – |

## Lưu ý

Whisper và Gipformer từng được dùng để lọc data huấn luyện, nên ZeroBench và cột tiếng Việt có thể hơi có lợi cho VietTiny. Chênh lệch khoảng 0,1 điểm chỉ tương đương vài từ.

Script: [`bench_public.py`](../data/vi/bench_public.py), [`bench_english.py`](../data/vi/bench_english.py).
