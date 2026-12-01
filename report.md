# Báo cáo Day 17 · Neural Network Architectures

**Họ tên:** Phạm Duy Thành · **MSSV:** 2A202604075 · **K5 L3 · Track 4**

MNIST: **55.000 train / 5.000 val / 10.000 test**, batch 128, 2 epoch mỗi lượt. Máy: AMD Ryzen 5 7535HS, CPU 4 luồng; Python 3.12.14, PyTorch 2.15.0+cu132. Accuracy ghi theo **%**; **±** là độ lệch chuẩn mẫu qua seed **0, 1, 2** (mỗi seed tạo lại split train/val). Số liệu lấy trực tiếp từ [results.csv](results.csv).

## 1. MLP và CNN

| Model / config | Tham số | val_acc, 3 seed |
|---|---:|---:|
| raw_mlp / default | 50.890 | 95,23 ± 0,41 |
| cnn / w8-flatten | 9.098 | 98,12 ± 0,16 |

CNN dùng cùng kernel ở mọi vị trí, tận dụng quan hệ lân cận và cần ít tham số hơn MLP **5,59 lần**. Với thiết lập lab, CNN chính xác hơn; đây cũng là so sánh hai quy trình huấn luyện khác nhau: MLP dùng SGD viết tay, CNN dùng AdamW. CNN gốc ở seed 0 giảm từ **98,22%** xuống **61,52%** khi dịch phải 4 pixel: pooling và head flatten chưa tạo tính bất biến với phép dịch.

## 2. Xáo pixel ở seed 0

| Model | val_acc gốc | val_acc xáo | Chênh lệch, điểm % |
|---|---:|---:|---:|
| raw_mlp | 94,82 | 95,28 | +0,46 |
| cnn w8-flatten | 98,22 | 94,50 | −3,72 |

Cùng một hoán vị được dùng cho train, val và test. MLP vẫn nhận đủ thông tin và học lại trọng số nối tới từng pixel; chênh lệch một seed chưa chứng minh cải thiện. CNN mất cấu trúc lân cận của nét chữ nên kernel cục bộ kém hiệu quả.

## 3. Thử nghiệm riêng lẻ ở seed 0 và chọn bằng val

| Model / config | val_acc (%) | val_shift4 (%) | params | p95_ms | train_s |
|---|---:|---:|---:|---:|---:|
| cnn / w8-flatten (gốc) | 98,22 | 61,52 | 9.098 | 1.364 | 44.3 |
| **cnn / w8-flatten-aug2** | **97,88** | **90,50** | **9.098** | **0.813** | **35.4** |
| cnn / w8-flatten-bn | 98,16 | 63,94 | 9.146 | 1.415 | 36.8 |
| lstm / default | 96,78 | 46,78 | 24.714 | 0.546 | 14.8 |
| mamba / default | 96,26 | 39,96 | 18.474 | 10.693 | 221.4 |

Ngưỡng: **98,22 − 0,50 = 97,72%**. Augmentation và BatchNorm đạt; chọn **cnn / w8-flatten-aug2** vì `val_shift4` cao nhất, rồi chạy thêm seed 1 và 2. Không dùng test để chọn. Mỗi ảnh train được dịch độc lập theo hai chiều trong [−2, 2], phần trống dùng nền sau chuẩn hóa. LSTM nhanh hơn CNN nhưng nhiều tham số và kém chính xác; Mamba quét từng hàng bằng vòng lặp Python nên chậm. Cả hai không đạt ngưỡng val.

## 4. Cấu hình đề xuất và kết quả cuối qua 3 seed

| CNN / config | val_acc (%) | val_shift4 (%) | test_acc (%) | shift2_acc (%) | shift4_acc (%) |
|---|---:|---:|---:|---:|---:|
| w8-flatten | 98,12 ± 0,16 | 60,35 ± 1,54 | 98,45 ± 0,09 | 95,26 ± 0,72 | 62,95 ± 1,17 |
| **w8-flatten-aug2** | **97,95 ± 0,08** | **89,73 ± 1,37** | **98,49 ± 0,03** | **97,77 ± 0,13** | **91,09 ± 1,31** |

Đề xuất **`--model cnn --augment 2`**: test dịch 4 pixel tăng **28,14 điểm %**, test gốc tương đương, vẫn **9.098 tham số**. Train trung bình: **38,8 → 35,3 s**; p95 CPU trung bình: **1.041 → 0.830 ms/ảnh** (batch 1, warm-up 10, đo 100 lần/lượt). Thời gian chịu ảnh hưởng tải máy; augmentation giữ nguyên kiến trúc khi suy luận. **Rủi ro:** chữ dịch quá xa bị cắt nét ở biên vẫn có thể nhận sai.

**Bonus và cách kiểm tra:** xem [phụ lục diffusion](diffusion_report.md). Công cụ hỗ trợ: Codex hỗ trợ triển khai, chạy thí nghiệm và soạn báo cáo; các số đo do mã trong repo thực chạy tạo ra.
