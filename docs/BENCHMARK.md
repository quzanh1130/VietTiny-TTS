# Benchmark

Mọi số của VietTiny là tự đo trên bản nén đang phát hành (`viettiny_int8.onnx`), văn bản đưa vào nguyên gốc. Các bảng đo đọc đúng chữ, không đo ngữ điệu. Tỉ lệ sai càng thấp càng tốt.

## Open TTS Leaderboard, tiếng Việt

249 câu, máy nghe Qwen3-ASR 1.7B, code chấm của [leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard).

| Giọng | v0.5 | v0.6.1 |
|---|---:|---:|
| Ngọc Huyền | 1,12% | 1,29% |
| Hải Đăng | 1,17% | 1,32% |

Số của model khác lấy từ bảng xếp hạng ngày 23/12/2026. Để kiểm chứng, VieNeu v3 Turbo chạy qua cùng quy trình cho 1,56%, so với 1,62% trên bảng.

## Open TTS Leaderboard, tiếng Anh

2.241 câu của 5 bộ Seed-TTS, CV3-Eval, MiniMax, ZTTS2-Mini và Gradium. Điểm chung là trung bình 5 bộ, cùng máy nghe và code chấm như trên.

| Giọng | Seed-TTS | CV3 | MiniMax | ZTTS2 | Gradium | Trung bình |
|---|---:|---:|---:|---:|---:|---:|
| Hải Đăng | 1,06% | 1,45% | 0,32% | 1,40% | 3,27% | 1,50% |
| Ngọc Huyền | 0,98% | 1,38% | 0,32% | 1,32% | 3,09% | 1,42% |
| Kokoro (af_heart), tự chạy lại | 0,79% | 1,04% | 0,21% | 0,58% | 6,76% | 1,88% |

- **Kiểm chứng:** Kokoro qua cùng quy trình cho 1,88%, so với 1,84% trên bảng xếp hạng ngày 23/12/2026.
- **Câu trùng data huấn luyện:** 148 câu của CV3 và ZTTS2 trùng hoặc gần giống câu đã dùng để train. Bỏ các câu này, Hải Đăng được 1,61%, Ngọc Huyền 1,52%, Kokoro 1,89%.
- **Đã sửa theo lỗi của Gradium:** v0.6.1 sửa cách đọc số, ngày giờ, mã, ký hiệu và viết tắt sau khi xem lỗi ở bộ này, nên điểm Gradium và điểm trung bình có lợi cho VietTiny. Trước khi sửa (v0.6), Hải Đăng được 6,89% ở Gradium và 2,22% trung bình; Ngọc Huyền 7,61% và 2,32%. Bốn bộ còn lại không đổi.

## ZeroBench

137 câu, gồm câu pha tiếng Anh, số, ngày tháng và viết tắt. Mỗi câu lấy kết quả tốt hơn giữa Whisper large-v3 và PhoWhisper large, theo code chấm của [ZeroBench](https://huggingface.co/datasets/zeroweight-ai/ZeroBench-TTS).

| VietTiny, trung bình 24 giọng | Tổng | Câu Việt | Pha tiếng Anh | Liên ngữ | Câu khó |
|---|---:|---:|---:|---:|---:|
| v0.5 | 1,72% | 0,67% | 2,03% | 2,33% | 2,14% |
| v0.6.1 | 1,01% | 0,22% | 1,55% | 1,11% | 1,22% |

- 14/24 giọng đạt từ 1,03% trở xuống, là mức của ZeroTTS.
- Số của model khác do ZeroBench công bố. Các model đó nhái 59 giọng mẫu, còn VietTiny dùng giọng có sẵn, nên so sánh này có lợi cho VietTiny.

## Câu công khai FLEURS và VIVOS

- **Tiếng Việt:** 200 câu (100 FLEURS, 100 VIVOS), máy nghe [Gipformer 1.5](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt), tính theo âm tiết.
- **Tiếng Anh:** 100 câu FLEURS, máy nghe [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), tính theo từ.
- **UTMOS:** điểm chất âm do máy chấm, trên 60 câu tiếng Việt, càng cao càng tốt.
- Các câu không trùng data huấn luyện. Mỗi câu tính sai tối đa 100%. Tốc độ đo trên Intel i5-14400F, số của VietTiny đo ở v0.5, cùng kiến trúc.

| Model | Dung lượng | Tiếng Việt | Tiếng Anh | UTMOS | Tốc độ |
|---|---:|---:|---:|---:|---:|
| **VietTiny-TTS v0.6.1** (24 giọng) | 6,1 MB | 3,9% | 2,4% | 2,72 | 78x, CPU |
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
| Trúc Ly | 1,48% | 3,9% | 3,4% | 2,6% | 5,2% |
| Ngọc Huyền | 0,80% | 3,8% | 3,5% | 2,2% | 5,3% |
| Hải Đăng | 1,06% | 3,9% | 3,7% | 2,7% | 5,0% |
| Adam bựa | 0,82% | 3,8% | 3,7% | 2,3% | 4,8% |
| Thiện Minh | 1,12% | 3,8% | 3,7% | 2,2% | 7,2% |
| Mai Anh | 1,13% | 3,8% | 3,7% | 2,4% | 6,0% |
| Thiền Tâm Đức | 0,96% | 4,1% | 5,5% | 2,4% | 4,3% |
| Minh Đức | 0,71% | 3,8% | 3,2% | 2,3% | 6,1% |
| Phạm Tuyên | 0,96% | 3,8% | 3,4% | 2,4% | 5,2% |
| Xuân Vĩnh | 1,10% | 3,9% | 4,5% | 2,5% | 6,4% |
| Thanh Bình | 1,50% | 4,5% | 4,6% | 2,6% | 4,6% |
| Ngọc Linh | 1,07% | 3,9% | 5,2% | 2,3% | 5,9% |
| Đoan Trang | 0,86% | 3,6% | 4,6% | 2,5% | 6,1% |
| Quỳnh Anh | 0,70% | 3,8% | 3,5% | 2,3% | 4,5% |
| Quốc Tuấn | 0,91% | 3,7% | 3,6% | 2,2% | 4,0% |
| Quang Sơn | 0,92% | 4,0% | 6,7% | 2,8% | 10,9% |
| Ngọc Trân | 1,09% | 4,0% | 5,5% | 3,0% | 8,1% |
| Thái Sơn | 0,92% | 4,3% | 6,5% | 2,3% | 9,8% |
| Thục Đoan | 0,94% | 4,0% | 5,2% | 2,4% | 10,0% |
| Thùy Dung | 1,51% | 4,5% | 5,4% | 2,4% | 13,6% |
| Minh Triết | 1,36% | 4,0% | 5,6% | 2,9% | 13,2% |
| Mỹ Duyên | 0,66% | 3,9% | 4,9% | 2,3% | 5,0% |
| Đức Trí | 0,65% | 3,6% | 3,9% | 2,3% | 4,1% |
| Kim Thanh | 1,00% | 4,1% | 3,8% | 2,2% | 4,1% |

## Lưu ý

Whisper và Gipformer từng được dùng để lọc data huấn luyện, nên ZeroBench và cột tiếng Việt có thể hơi có lợi cho VietTiny. Chênh lệch khoảng 0,1 điểm chỉ tương đương vài từ.

Script: [`bench_public.py`](../data/vi/bench_public.py), [`bench_english.py`](../data/vi/bench_english.py).
