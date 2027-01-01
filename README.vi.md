# VietTiny-TTS

[English](README.md) | **Tiếng Việt**

Model đọc tiếng Việt và tiếng Anh siêu nhẹ, chạy offline trên CPU.

[![Dùng thử](https://img.shields.io/badge/▶_Dùng_thử-d9480f?style=for-the-badge)](https://huggingface.co/spaces/anhnq1130/VietTiny-TTS)
[![Nghe 30 giọng](https://img.shields.io/badge/▶_Nghe_30_giọng-1d6b45?style=for-the-badge)](https://quzanh1130.github.io/VietTiny-TTS/)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-ffd21e?style=for-the-badge)](https://huggingface.co/anhnq1130/VietTiny-TTS)

- **Nhỏ:** 6,8 triệu tham số, bản nén 7,1 MB
- **Nhanh:** khoảng 70 lần thời gian thực trên CPU, đọc tới đâu phát tới đó
- **Song ngữ:** tiếng Việt, tiếng Anh và câu pha hai thứ tiếng
- **30 giọng** Bắc, Trung, Nam, đọc truyền cảm
- **Chạy ở đâu cũng được:** Python hoặc ngay trong trình duyệt, không cần mạng hay GPU

https://github.com/user-attachments/assets/9f560e2d-ad6e-49a9-9b32-17b46bb3d527

### Dự án dùng VietTiny-TTS

- **[ReadSpeech](https://chromewebstore.google.com/detail/readspeech/fphaknnfkgaaabmgphoggnhfpbcljoib)**: tiện ích Chrome biến trang truyện, bài báo thành sách nói và lồng tiếng Việt cho video YouTube. VietTiny-TTS là giọng mặc định, chạy ngay trên máy.

## Cài đặt

Cần Python 3.10 trở lên.

```bash
git clone https://github.com/quzanh1130/VietTiny-TTS.git
cd VietTiny-TTS
pip install -r requirements-vi.txt
python data/vi/say.py "Xin chào, hôm nay bạn thế nào?" xinchao.wav hai_dang
```

```python
import sys
sys.path.insert(0, "data/vi")
from say import VietTiny

tts = VietTiny()
audio = tts.synthesize("Xin chào các bạn!", voice="truc_ly")  # float32, mono, 24 kHz

for chunk in tts.stream("Đọc tới đâu, phát tới đó.", voice="hai_dang"):
    ...
```

Chạy trong trình duyệt:

```bash
cp web/* models/viettiny/
python -m http.server 8000 --directory models/viettiny  # mở http://localhost:8000
```

Code mẫu cho C++, Rust, WebAssembly, WebGPU, Node.js, sherpa-onnx: [docs/INTEGRATION.md](docs/INTEGRATION.md)

Bản không nén và file PyTorch có trên [Hugging Face](https://huggingface.co/anhnq1130/VietTiny-TTS).

## Giọng đọc

| Giọng | Mã | Giới tính | Miền | Nghe thử |
|---|---|---|---|---|
| Trúc Ly | `truc_ly` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/truc_ly_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_truc_ly.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/truc_ly_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/truc_ly_3.mp3) |
| Ngọc Huyền | `ngoc_huyen` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_huyen_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_ngoc_huyen.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_huyen_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_huyen_3.mp3) |
| Hải Đăng | `hai_dang` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hai_dang_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_hai_dang.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hai_dang_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hai_dang_3.mp3) |
| Adam bựa | `adam_bua` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/adam_bua_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_adam_bua.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/adam_bua_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/adam_bua_3.mp3) |
| Thiện Minh | `thien_minh` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_minh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thien_minh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_minh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_minh_3.mp3) |
| Mai Anh | `mai_anh` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/mai_anh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_mai_anh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/mai_anh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/mai_anh_3.mp3) |
| Thiền Tâm Đức | `thien_tam_duc` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_tam_duc_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thien_tam_duc.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_tam_duc_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thien_tam_duc_3.mp3) |
| Minh Đức | `minh_duc` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_duc_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_minh_duc.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_duc_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_duc_3.mp3) |
| Phạm Tuyên | `pham_tuyen` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/pham_tuyen_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_pham_tuyen.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/pham_tuyen_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/pham_tuyen_3.mp3) |
| Xuân Vĩnh | `xuan_vinh` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/xuan_vinh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_xuan_vinh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/xuan_vinh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/xuan_vinh_3.mp3) |
| Thanh Bình | `thanh_binh` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thanh_binh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thanh_binh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thanh_binh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thanh_binh_3.mp3) |
| Ngọc Linh | `ngoc_linh` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_linh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_ngoc_linh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_linh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_linh_3.mp3) |
| Đoan Trang | `doan_trang` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/doan_trang_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_doan_trang.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/doan_trang_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/doan_trang_3.mp3) |
| Quỳnh Anh | `quynh_anh` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quynh_anh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_quynh_anh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quynh_anh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quynh_anh_3.mp3) |
| Quốc Tuấn | `quoc_tuan` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quoc_tuan_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_quoc_tuan.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quoc_tuan_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quoc_tuan_3.mp3) |
| An Nhiên | `an_nhien` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/an_nhien_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_an_nhien.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/an_nhien_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/an_nhien_3.mp3) |
| Nhật Minh | `nhat_minh` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/nhat_minh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_nhat_minh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/nhat_minh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/nhat_minh_3.mp3) |
| Hoàng Long | `hoang_long` | Nam | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hoang_long_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_hoang_long.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hoang_long_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/hoang_long_3.mp3) |
| Bảo Ngọc | `bao_ngoc` | Nữ | Bắc | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/bao_ngoc_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_bao_ngoc.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/bao_ngoc_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/bao_ngoc_3.mp3) |
| Quang Sơn | `quang_son` | Nam | Trung | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quang_son_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_quang_son.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quang_son_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/quang_son_3.mp3) |
| Ngọc Trân | `ngoc_tran` | Nữ | Trung | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_tran_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_ngoc_tran.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_tran_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/ngoc_tran_3.mp3) |
| Thái Sơn | `thai_son` | Nam | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thai_son_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thai_son.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thai_son_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thai_son_3.mp3) |
| Thục Đoan | `thuc_doan` | Nữ | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuc_doan_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thuc_doan.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuc_doan_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuc_doan_3.mp3) |
| Thùy Dung | `thuy_dung` | Nữ | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuy_dung_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_thuy_dung.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuy_dung_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/thuy_dung_3.mp3) |
| Minh Triết | `minh_triet` | Nam | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_triet_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_minh_triet.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_triet_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/minh_triet_3.mp3) |
| Mỹ Duyên | `my_duyen` | Nữ | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/my_duyen_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_my_duyen.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/my_duyen_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/my_duyen_3.mp3) |
| Đức Trí | `duc_tri` | Nam | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/duc_tri_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_duc_tri.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/duc_tri_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/duc_tri_3.mp3) |
| Kim Thanh | `kim_thanh` | Nữ | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/kim_thanh_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_kim_thanh.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/kim_thanh_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/kim_thanh_3.mp3) |
| Tường Vy | `tuong_vy` | Nữ | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuong_vy_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_tuong_vy.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuong_vy_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuong_vy_3.mp3) |
| Tuấn Kiệt | `tuan_kiet` | Nam | Nam | [Giới thiệu](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuan_kiet_1.mp3) · [Đọc truyện](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/story_tuan_kiet.mp3) · [Việt–Anh](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuan_kiet_4.mp3) · [English](https://cdn.jsdelivr.net/gh/quzanh1130/VietTiny-TTS@main/docs/samples/tuan_kiet_3.mp3) |

## Benchmark

Tỉ lệ đọc sai (WER), càng thấp càng tốt.

### Tiếng Việt và tiếng Anh

Gồm cả 10 model trên [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) có điểm ở cả hai thứ tiếng, và vài model chuyên tiếng Việt.

| Model | Tham số | Tiếng Việt | Tiếng Anh | [ZeroBench](https://huggingface.co/datasets/zeroweight-ai/ZeroBench-TTS) (vi) |
|---|---:|---:|---:|---:|
| OmniVoice | 810M | **1,12%** | 3,94% | 4,13% |
| OmniVoice Vietnamese | 810M | 1,21% | – | – |
| **VietTiny-TTS v0.7** | **6,8M** | 1,35% | 1,74% | 1,08% |
| VieNeu-TTS v3 Nano | 48M | 1,57% | – | – |
| Scyllasband | 160M | 1,61% | 2,75% | – |
| VieNeu-TTS v3 Turbo | 130M | 1,62% | – | – |
| Pokka | 421M | 1,98% | **1,44%** | – |
| Fish Audio Drama 3 | 35,0B | 2,34% | 3,23% | – |
| Higgs TTS 3 | 4,7B | 2,86% | 3,31% | – |
| Magpie TTS | 310M | 3,54% | 8,67% | – |
| VoxCPM2 | 2,4B | 3,56% | 5,27% | – |
| SeamlessM4T v2 | 1,7B | 9,13% | 5,56% | – |
| Audio8 TTS | 940M | 21,02% | 3,41% | – |
| Supertonic 3 | 100M | 23,62% | 3,61% | – |
| ZeroTTS | – | – | – | **1,03%** |
| viXTTS | – | – | – | 18,40% |

### Tiếng Anh

Năm hạng đầu và các model quen thuộc trong 57 model. [Danh sách đầy đủ](docs/BENCHMARK.md)

| Hạng | Model | Tham số | WER |
|---:|---|---:|---:|
| 1 | NeuTTS Mini | 47M | **1,07%** |
| 2 | Tiny-Voca | 4,5M | 1,10% |
| 3 | Micro-Voca | 2,3M | 1,11% |
| 4 | Pokka | 421M | 1,44% |
| 5 | Pokka Mini | 120M | 1,50% |
| ~11 | **VietTiny-TTS v0.7** | **6,8M** | 1,74% |
| 12 | Kokoro | 82M | 1,84% |
| 22 | IndexTTS 2.5 | 1,7B | 2,72% |
| 27 | Qwen3-TTS | 1,9B | 2,87% |
| 29 | Pocket TTS | 100M | 3,17% |
| 38 | Supertonic 3 | 100M | 3,61% |
| 41 | CosyVoice 3 | – | 3,68% |
| 43 | Chatterbox | 800M | 3,75% |
| 48 | Voxtral TTS | 4,0B | 3,96% |

### Các model nhẹ

Trên câu FLEURS và VIVOS:

| Model | Dung lượng | Tiếng Việt | Tiếng Anh | Tốc độ trên CPU |
|---|---:|---:|---:|---:|
| **VietTiny-TTS v0.7** | **7,1 MB** | 4,0% | 2,8% | **~70x** |
| VieNeu-TTS v3 Turbo | 336 MB | 4,5% | 6,6% | – |
| VieNeu-TTS Nano | 282 MB | **3,5%** | 11,7% | 6,7x |
| Piper | 63 MB | 5,7% | 2,6% | 34x |
| MMS-TTS | 145 MB | 9,9% | 6,6% | 4,8x |
| Supertonic 3 | 398 MB | 11,8% | 2,4% | 4,3x |
| Kokoro 82M | 326 MB | – | **2,0–2,6%** | – |

Số của VietTiny là tự đo trên bản nén: Leaderboard dùng giọng mặc định Hải Đăng, các cột khác là trung bình 30 giọng. Điểm tiếng Anh đo sau khi sửa cách đọc số và ký hiệu dựa trên lỗi ở bộ Gradium; trước khi sửa (v0.6) là 2,22%, ngang hạng 18. Bảng xếp hạng lấy ngày 29/12/2026 (v1.12.0); VietTiny chưa được chấm chính thức. Trên ZeroBench, các model khác phải nhái giọng mẫu còn VietTiny dùng giọng có sẵn. Cách đo và kết quả từng giọng: [BENCHMARK.md](docs/BENCHMARK.md).

## Tốc độ theo cách chạy

**Máy tính** (Intel Core i5-14400F, RTX 4060 Ti)

| Cách chạy | Tiếng đầu tiên | Đọc 14 giây | So với thời gian thực |
|---|---:|---:|---:|
| Python, 4 luồng | 10 ms | 161 ms | 87x |
| C++, 4 luồng | 11 ms | 163 ms | 86x |
| Rust, 4 luồng | 11 ms | 164 ms | 85x |
| Node.js, 2 luồng | 10 ms | 206 ms | 68x |
| sherpa-onnx, 4 luồng | 54 ms | 127 ms | **106x** |
| WebAssembly, 1 luồng | 27 ms | 752 ms | 19x |
| WebAssembly, 4 luồng | 14 ms | 310 ms | 45x |
| WebGPU | 152 ms | 528 ms | 27x |
| CUDA | 11 ms | 106 ms | **133x** |

**Máy tính bảng Android** (CPU Snapdragon 685, RAM 4 GB)

| Cách chạy | Tiếng đầu tiên | Đọc 14 giây | So với thời gian thực |
|---|---:|---:|---:|
| C++, 1 luồng | 76 ms | 2,15 s | 6,5x |
| C++, 2 luồng | 64 ms | 1,38 s | **10x** |
| WebAssembly, 1 luồng | 190 ms | 5,75 s | 2,4x |
| WebAssembly, 4 luồng | 95 ms | 2,91 s | 4,8x |

Đo với bản v0.6.1; bản v0.7 chậm hơn không quá khoảng 10%. Bản web đo trong Chrome. "Tiếng đầu tiên" đo với đoạn 6 giây. Code mẫu và cách đo: [docs/INTEGRATION.md](docs/INTEGRATION.md)

## Huấn luyện

Kiến trúc, data và các bước huấn luyện: [TRAINING.md](docs/TRAINING.md).

## Hạn chế

- Tên riêng nước ngoài và từ tiếng Anh hiếm có thể bị đọc sai.
- Chưa nhái được giọng mới và chưa chọn được kiểu đọc.

Vui lòng không dùng model để giả mạo người khác, và ghi rõ đây là giọng do máy tạo khi đăng công khai.

## Ghi nguồn

Phát triển từ [Chotu-TTS v0.3](https://github.com/KingNish24/chotu-tts). Data huấn luyện tạo bằng [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS), [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) và [Bambu Breeze](https://huggingface.co/Achilles822/bambu-breeze). Bảng phát âm lấy từ [sea-g2p](https://pypi.org/project/sea-g2p/). Danh sách đầy đủ: [NOTICE](NOTICE).

## Giấy phép

[Apache 2.0](LICENSE)
