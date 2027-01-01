# Kiến trúc và huấn luyện

## Model

Gồm ba phần, tổng cộng khoảng 6,8 triệu tham số:

- **Phần đoán nhịp và ngữ điệu** (2,0 triệu): đọc trước cả đoạn 2-5 câu rồi quyết định độ dài, cao độ và độ to của từng âm, cùng các quãng nghỉ. Từ v0.7, mọi giọng dùng chung mạng này: mỗi giọng được so với mức trung bình của chính nó, nên mạng học cách đọc chứ không học chất giọng. Bản ONNX nhận ra giọng bằng cách tra bảng, nên vector giọng trộn hay giọng lạ sẽ đọc theo giọng gần nhất.
- **Phần đoán cách đọc** (0,45 triệu): transformer nhỏ của Chotu-TTS v0.3, đoán âm sắc và đường cao độ chi tiết từ âm vị, theo ngữ điệu mà phần trên đưa ra. Được train tiếp cho tiếng Việt, nhìn được tới 160 âm vị phía sau để ngữ điệu theo cả câu.
- **Vocoder** (4,3 triệu): mạng nơ-ron mới, theo ý tưởng của [Vocos](https://github.com/gemelo-ai/vocos), thay cho vocoder của Chotu để tiếng mềm hơn. Tạo sóng âm 24 kHz theo từng đoạn.

## Data

Các giọng học từ giọng do VieNeu-TTS v3 Turbo đọc: 57.596 câu (khoảng 57 giờ), trong đó 6.208 câu tiếng Anh và 10.088 câu tiếng Việt có từ tiếng Anh. Bản v0.4 thêm 6.493 đoạn nhiều câu (khoảng 22 giờ), lấy lời từ truyện đã hết bản quyền trên Wikisource và từ Wikipedia. Bản v0.5 thêm 3.127 đoạn kể chuyện và đối thoại (khoảng 10 giờ) do VoxCPM2 đọc diễn cảm, nhái theo Ngọc Huyền và Hải Đăng của VieNeu. Hai giọng này lấy nhịp và cách ngắt câu từ VoxCPM2, còn chất giọng vẫn từ VieNeu. Bản v0.6 làm như vậy cho 22 giọng còn lại (7.793 đoạn, khoảng 27 giờ), và thêm 2.073 câu tiếng Anh (khoảng 3 giờ) do Kokoro đọc. Khi gặp câu toàn tiếng Anh, mỗi giọng dùng nhịp pha giữa giọng của mình và giọng Mỹ của Kokoro. Bản v0.7 thêm 6 giọng của Bambu Breeze (3.133 đoạn, khoảng 9 giờ); ngữ điệu của tất cả các giọng được train lại cùng lúc. Với câu toàn tiếng Anh, từ v0.7 nhịp vẫn pha nửa giọng mình nửa giọng Mỹ, còn phát âm lấy 95% của giọng Mỹ và mỗi âm dài ít nhất 37,5 ms.

## Đổi chữ thành âm

`data/vi/g2p.py` và `web/g2p.js` là hai bản cho cùng kết quả, tổng cộng 1,6 MB, không cần thư viện ngoài:

- **Bảng tra** 109.000 mục cho tiếng Việt và tiếng Anh (`web/lexicon.txt.gz`). Trên câu tiếng Việt, 99,6% số từ cho âm giống hệt `sea-g2p`, trên câu tiếng Anh là 96,7%.
- **Mạng nhỏ đoán cách đọc** từ tiếng Anh lạ (`web/letters.onnx`), đúng hoàn toàn khoảng 82% số từ chưa gặp.
- **Bảng ngữ cảnh** cho 77 từ tiếng Anh viết giống mà đọc khác, như "I read it yesterday" và "I like to read". Chọn đúng 96% trên 772 câu chưa gặp.

## Các bước huấn luyện

Các bước nằm trong [`data/vi`](../data/vi), chạy từ thư mục gốc của repo:

| Bước | File |
|---|---|
| Chọn câu | `build_text.py`, `build_spoken.py`, `pick_text.py`, `build_english.py` (câu có từ tiếng Anh), `english_sentences.py` (câu tiếng Anh), `more_voices.py`, `build_passages.py` (đoạn nhiều câu) |
| Cho VieNeu đọc | `generate_vieneu.py`, `generate_voices.sh` |
| Lọc câu đọc sai | `qc_asr.py` |
| Căn âm vị, lấy đặc trưng | `align.py`, `extract.py` (gộp trong `prepare_voices.sh`, `prepare_english.sh`, `prepare_more.sh`, `prepare_sentences.sh`, `prepare_passages.sh`) |
| Tạo điểm bắt đầu | `init_from_english.py`, `init_voices.py`, `grow_voices.py` (thêm giọng vào model có sẵn) |
| Huấn luyện phần đoán cách đọc | `train_predictor.sh`, `train_e2e.sh`, `train_voices.sh` |
| Huấn luyện phần đoán nhịp | `train_rhythm.py`, sau đó `training/train.py` để chỉnh cả phần đoán cách đọc |
| Huấn luyện vocoder | `train_neural.sh` |
| Thêm giọng cho model đã train | `train_more.sh` |
| Đổi chữ thành âm | `build_web_lexicon.py`, `build_words.py`, `build_homographs.py`, `train_letters.py`, `test_g2p.py` |
| Dạy cách đọc truyền cảm bằng VoxCPM2 | `build_styled.py`, `generate_voxcpm.py`, `qc_gipformer.py`, `train_styled.sh` (hai giọng đầu), `train_styled_more.sh` (22 giọng còn lại), `styled_voices.py` |
| Dạy nhịp tiếng Anh bằng Kokoro | `generate_kokoro.py`, `styled_voices.py english` |
| Thêm giọng Bambu, train ngữ điệu chung (v0.7) | `generate_bambu.py`, `shared_style.py`, `word_joints.py` (từ ghép), gộp trong `train_shared.sh` |
| Chỉnh tốc độ đọc | `calibrate_pace.py` |
| Xuất ONNX và nén | [`training/export_neural.py`](../training/export_neural.py) |
| Chấm điểm | `bench_public.py`, `bench_english.py`, `english_eval.py`, `evaluate.py`, `voices_eval.py`, `prosody_eval.py` |

Đây là script nghiên cứu, một số đường dẫn trong `runs/` trỏ tới kết quả của bước trước nên bạn có thể phải sửa. Tài liệu gốc về định dạng data và các giai đoạn train: [`training/README.md`](../training/README.md).

Lệnh `chotu-tts` và thư mục `examples/` thuộc dự án gốc, dành cho model tiếng Anh.
