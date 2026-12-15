# PlateSynth – Dữ liệu giả lập biển số xe Việt Nam cho YOLO / OCR

![CI](https://github.com/HoangPhuc233/platesynth/actions/workflows/ci.yml/badge.svg)

Bộ công cụ chuẩn bị dữ liệu cho bài toán **nhận diện biển số xe**:

1. **Sinh dữ liệu giả lập (synthetic data)**: ảnh biển số Việt Nam (1 dòng, 2 dòng ô tô, xe máy; nền trắng/vàng/xanh) được đặt vào ảnh nền với phối cảnh nghiêng, mờ, nhiễu, bóng đổ và nén JPEG. Vì tự vẽ ra nên **nhãn chính xác tuyệt đối**, không tốn công gán tay.
2. **Xuất nhiều định dạng cùng lúc**:
   - YOLO detect (bounding box) hoặc YOLO segment (đa giác 4 góc), kèm `data.yaml`.
   - **COCO 1.0** (bbox + segmentation + thuộc tính `text`, `layout`, `color`): định dạng CVAT hỗ trợ nhập, dùng để xem lại hoặc sửa nhãn.
   - **Ảnh cắt đã nắn thẳng + `labels.tsv`** cho bài toán OCR đọc ký tự.
3. **Kiểm tra chất lượng dataset** trước khi huấn luyện, dùng được cho **mọi dataset YOLO** (kể cả export từ CVAT): phát hiện nhãn sai lớp, hộp lòi ra ngoài ảnh, hộp trùng, hộp quá nhỏ, ảnh thiếu nhãn, nhãn mồ côi, ảnh trùng lặp và **ảnh trùng giữa train/val (rò rỉ dữ liệu)**. Kết quả là một báo cáo HTML kèm ảnh minh hoạ.
4. **Huấn luyện YOLOv8n** chỉ bằng dữ liệu giả lập, đánh giá trên tập val và một **tập kiểm thử khó** (biển nhỏ, mờ, nhiễu nặng).

![Ảnh mẫu](docs/samples.jpg)

*Ảnh mẫu, khung xanh là nhãn được sinh tự động. Tập khó: [docs/samples_hard.jpg](docs/samples_hard.jpg).*

## Kết quả

*Đang huấn luyện, kết quả sẽ được cập nhật.*

### Công cụ kiểm tra bắt lỗi gán nhãn

`scripts/demo_broken_dataset.py` tạo một bản sao dataset rồi cài vào **22 lỗi thường gặp khi gán nhãn tay**: nhầm lớp, hộp lệch ra ngoài ảnh, gán 2 lần một vật, hộp siêu nhỏ do bấm nhầm, quên lưu nhãn, và ảnh train bị copy nhầm sang val. Công cụ kiểm tra **bắt được cả 22 lỗi**:

```
[LỖI] Mã lớp không tồn tại: 5
[LỖI] Toạ độ nằm ngoài ảnh: 4
[LỖI] Ảnh trùng giữa train và val (rò rỉ dữ liệu): 3
[cảnh báo] Hai hộp gần như trùng nhau: 4
[cảnh báo] Ảnh không có file nhãn: 3
[cảnh báo] Hộp quá nhỏ: 3
12 lỗi, 10 cảnh báo
```

Báo cáo mẫu: [docs/qa_report_broken.html](docs/qa_report_broken.html) (dataset có lỗi) và [docs/qa_report_synth.html](docs/qa_report_synth.html) (dataset sạch). Tải file về rồi mở bằng trình duyệt.

## Cách dùng

```bash
pip install -r requirements.txt

# Sinh 2.500 ảnh (2.000 train / 500 val)
python -m platesynth generate --out data/synth --n 2500 --seed 1

# Tập kiểm thử khó: biển nhỏ hơn, mờ và nhiễu nặng hơn
python -m platesynth generate --out data/hard_test --n 500 --val 1.0 --seed 99 --hard

# Dùng ảnh nền thật (đường phố, bãi xe) thay cho nền tự sinh
python -m platesynth generate --out data/real_bg --n 1000 --backgrounds path/to/photos

# Nhãn đa giác cho YOLO segment
python -m platesynth generate --out data/seg --n 1000 --task segment

# Kiểm tra chất lượng một dataset YOLO bất kỳ; --strict trả mã lỗi 1 để chặn trong CI
python -m platesynth check data/synth --report report.html --strict

# Huấn luyện + đánh giá (cần: pip install ultralytics)
python scripts/train_yolo.py --data data/synth/data.yaml --hard data/hard_test/data.yaml --epochs 15 --imgsz 320
```

### Cấu trúc dữ liệu sinh ra

```
data/synth/
├── data.yaml                     # dùng trực tiếp cho Ultralytics YOLO
├── images/{train,val}/*.jpg
├── labels/{train,val}/*.txt      # YOLO: "0 cx cy w h" (hoặc đa giác khi --task segment)
├── annotations/instances_{train,val}.json   # COCO 1.0, có thuộc tính text/layout/color
├── ocr/{train,val}/*.png + labels.tsv       # ảnh biển đã nắn thẳng + chuỗi ký tự
└── stats.json                    # số ảnh, số biển theo loại và màu
```

### Mở dữ liệu trong CVAT

Các bước dưới đây theo cách nhập COCO 1.0 của CVAT; repo chưa có test tự động với CVAT.

1. Tạo task mới, nhãn `plate` (thêm thuộc tính `text`, `layout`, `color` nếu muốn), tải lên ảnh trong `images/train`.
2. Vào **Actions → Upload annotations → COCO 1.0**, chọn file `annotations/instances_train.json`.
3. Hộp và đa giác hiện ngay trên ảnh để kiểm tra hoặc chỉnh sửa. Sau đó export **YOLO 1.1** và chạy `platesynth check` để kiểm tra lại.

## Cách hoạt động

| Bước | Chi tiết |
|---|---|
| Chuỗi biển số | Mã tỉnh thật (11–99), seri chữ, số `123.45` hoặc `1234`; 3 kiểu bố cục theo tỉ lệ kích thước thật (520×110, 330×165, 190×140 mm) |
| Vẽ biển | Pillow, font hẹp đậm (Bahnschrift Bold Condensed trên Windows, DejaVu trên Linux), viền, bo góc, lệch màu nhẹ; ghi lại hộp của **từng ký tự** |
| Ghép vào ảnh | Ma trận phối cảnh (homography) ngẫu nhiên: xoay, nhìn xiên, co méo; các biển trong một ảnh không chồng lên nhau; 5% ảnh không có biển để giảm báo nhầm |
| Ảnh nền | Tự sinh (dải màu, khối hình, vạch đường, chữ gây nhiễu như "TAXI", "HOTLINE 1900") hoặc cắt từ ảnh thật |
| Tăng cường | Bóng đổ, sáng/tối, tương phản, mờ Gauss, nhoè chuyển động, nhiễu cảm biến, nén JPEG chất lượng thấp |
| Nhãn | Toạ độ 4 góc biển sau biến đổi là nhãn đa giác; bbox lấy từ đa giác nên luôn khớp tuyệt đối |
| Tái lập | Mỗi ảnh có seed riêng `(seed, i)`: cùng seed thì sinh lại đúng bộ dữ liệu cũ |

**Kiểm tra chất lượng:** đọc toàn bộ ảnh và nhãn, kiểm tra định dạng từng dòng, mã lớp theo `data.yaml`, toạ độ (cả tâm lẫn cạnh hộp), kích thước theo pixel thật, IoU giữa các hộp cùng lớp. Ảnh trùng được tìm bằng MD5 (giống hệt) và **difference hash 64 bit** (gần giống, kể cả khi khác mức nén), so sánh giữa mọi cặp ảnh bằng numpy.

## Giới hạn

- Mô hình chỉ được huấn luyện và đánh giá trên **dữ liệu giả lập**, chưa kiểm tra trên ảnh camera thật. Khi có ảnh thật, cách làm hợp lý là gán nhãn khoảng vài trăm ảnh bằng CVAT, rồi trộn với dữ liệu giả lập hoặc fine-tune tiếp.
- Ảnh nền tự sinh đơn giản hơn đường phố thật; dùng `--backgrounds` với ảnh thật sẽ sát thực tế hơn.
- Chưa có biển đỏ (quân đội), biển ngoại giao và biển tạm.

## Kiểm thử

```bash
python -m pytest -q
```

Test kiểm tra: định dạng chuỗi biển số, hộp ký tự nằm trong biển, dataset sinh ra không có lỗi và COCO/OCR khớp số lượng với YOLO, cùng seed cho cùng kết quả, và công cụ kiểm tra bắt được từng loại lỗi cài sẵn. CI chạy test, sinh một dataset nhỏ, chạy `check --strict` và đính kèm báo cáo HTML.
