"""Voices of the multi-speaker model: (spk_id, slug, VieNeu preset, gender/region). spk_id 0 is the original datasets/vi.

RELEASED is the list of the published model, in its order.
"""
VOICES = [
    (0, "minh_quan", "Minh Quân", "Nam, Bắc"),
    (1, "truc_ly", "Trúc Ly", "Nữ, Bắc"),
    (2, "ngoc_huyen", "Ngọc Huyền", "Nữ, Bắc"),
    (3, "hai_dang", "Hải Đăng", "Nam, Bắc"),
    (4, "quang_son", "Quang Sơn", "Nam, Trung"),
    (5, "ngoc_tran", "Ngọc Trân", "Nữ, Trung"),
    (6, "thai_son", "Thái Sơn", "Nam, Nam"),
    (7, "thuc_doan", "Thục Đoan", "Nữ, Nam"),
    # From here on: v0.3. VieNeu's "Minh Quân" is an old name of "Hải Đăng", so 0 and 3 are the same voice.
    (8, "adam_bua", "Adam bựa", "Nam, Bắc"),
    (9, "thien_minh", "Thiện Minh", "Nam, Bắc"),
    (10, "mai_anh", "Mai Anh", "Nữ, Bắc"),
    (11, "thuy_dung", "Thùy Dung", "Nữ, Nam"),
    (12, "thien_tam_duc", "Thiền Tâm Đức", "Nam, Bắc"),
    (13, "minh_duc", "Minh Đức", "Nam, Bắc"),
    (14, "pham_tuyen", "Phạm Tuyên", "Nam, Bắc"),
    (15, "xuan_vinh", "Xuân Vĩnh", "Nam, Bắc"),
    (16, "thanh_binh", "Thanh Bình", "Nam, Bắc"),
    (17, "ngoc_linh", "Ngọc Linh", "Nữ, Bắc"),
    (18, "doan_trang", "Đoan Trang", "Nữ, Bắc"),
    (19, "minh_triet", "Minh Triết", "Nam, Nam"),
    (20, "my_duyen", "Mỹ Duyên", "Nữ, Nam"),
    (21, "quynh_anh", "Quỳnh Anh", "Nữ, Bắc"),
    (22, "duc_tri", "Đức Trí", "Nam, Nam"),
    (23, "kim_thanh", "Kim Thanh", "Nữ, Nam"),
    (24, "adam", "Adam", "Nam, Nam"),
    (25, "quoc_tuan", "Quốc Tuấn", "Nam, Bắc"),
]

# v0.7: voices of Bambu Breeze. Rows 26-59 hold the expressive readings and the American voices, see styled_voices.py.
BAMBU = [
    (60, "an_nhien", "An Nhiên", "Nữ, Bắc"),
    (61, "nhat_minh", "Nhật Minh", "Nam, Bắc"),
    (62, "hoang_long", "Hoàng Long", "Nam, Bắc"),
    (63, "tuong_vy", "Tường Vy", "Nữ, Nam"),
    (64, "tuan_kiet", "Tuấn Kiệt", "Nam, Nam"),
    (65, "bao_ngoc", "Bảo Ngọc", "Nữ, Bắc"),
]
RELEASED = [v for v in VOICES if v[1] not in ("minh_quan", "adam")] + BAMBU  # minh_quan is hai_dang under an older name
