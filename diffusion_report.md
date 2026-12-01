# Bonus diffusion · Phạm Duy Thành · 2A202604075

Đã hoàn thành attention viết tay (TODO-A), forward noising `q_sample` (TODO-D1), loss dự đoán nhiễu (TODO-D2) và selective scan Mamba (TODO-M). Cả bảy test trong `tests/test_extra.py` đều PASS.

## Thiết lập thực nghiệm

TinyUNet có **349.633 tham số**, self-attention tại độ phân giải 7×7, MNIST **55.000 ảnh train**, batch 128, **3 epoch**, **T = 200**, seed **0**. Dùng NVIDIA GeForce RTX 4050 Laptop GPU 6 GB, Python 3.12.14, PyTorch 2.15.0+cu132 và torchvision 0.29.2+cu132. Huấn luyện mất **40,7 giây**; loss trung bình từng epoch: **0,1310 → 0,0423 → 0,0362**.

`q_sample` tính trực tiếp `x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * noise`. Khi train, mỗi ảnh có timestep ngẫu nhiên và nhiễu Gaussian mới; mạng học dự đoán nhiễu bằng MSE. Cả ba lượt sinh dùng cùng trọng số, DDIM **eta = 1**, batch 64 và đặt lại seed 0 trước mỗi lượt. Có warm-up và đồng bộ CUDA khi đo. Reset seed giữ cùng nhiễu khởi đầu; các ảnh cùng ô có thể khác chữ số vì số bước và chuỗi nhiễu giữa các bước khác nhau.

## Số đo và ảnh thực tế

Nguồn: [diffusion.csv](diffusion.csv). Thời gian là cho **cả batch 64 ảnh**; `ms_per_call` là cho một lần gọi mạng trên batch này.

| Lần gọi mạng | Giây / 64 ảnh | ms / lần gọi | Tăng tốc so với 200 bước |
|---:|---:|---:|---:|
| 200 | 1.99 | 10.0 | 1× |
| 20 | 0.20 | 9.9 | ≈9,95× |
| 5 | 0.05 | 9.4 | ≈39,8× |

| 200 lần gọi | 20 lần gọi | 5 lần gọi |
|---|---|---|
| ![MNIST sinh bằng 200 lần gọi](samples_200.png) | ![MNIST sinh bằng 20 lần gọi](samples_20.png) | ![MNIST sinh bằng 5 lần gọi](samples_5.png) |

Quan sát: **200 bước** cho nét khá sạch nhưng một số chữ còn méo; **20 bước** vẫn có nhiều chữ nhận ra được và nhanh hơn gần 10 lần; **5 bước** để lại nền nhiễu, bóng nét và hình khó đọc hơn dù nhanh nhất. Chi phí một lần gọi gần tương đương nên tổng thời gian gần tỉ lệ số bước. Đề xuất 20 bước cho xem thử nhanh; dùng 200 bước khi ưu tiên độ sạch. Đây là nhận xét trực quan trên một batch, chưa có FID hay đánh giá nhiều seed để kết luận chất lượng định lượng.

## Chạy lại bài làm

**Kết quả kiểm tra cuối:** `tests/test_todos.py` **7/7 PASS**, `tests/test_extra.py` **7/7 PASS**, `verify.py --rerun 2` **13/13 mục PASS**. Checker đã train lại `raw_mlp / default / seed 2` và `cnn / w8-flatten / seed 0`; mọi accuracy khớp CSV trong ngưỡng **0,003**. `results.csv` có **14 lượt phân loại**, cùng 55.000 ảnh train, không trùng tổ hợp model/config/seed/permute; bonus có đủ ba dòng và ba ảnh mẫu.

Trong PowerShell tại thư mục gốc, dùng môi trường `.venv` đã cài dependency; không cần activate:

```powershell
.\.venv\Scripts\python.exe -X utf8 tests/test_todos.py
.\.venv\Scripts\python.exe -X utf8 tests/test_extra.py
.\.venv\Scripts\python.exe -X utf8 verify.py --rerun 2
```

Để tái tạo phân loại mà vẫn giữ `results.csv` đã nộp, dùng **một tên CSV mới chưa tồn tại** cho `--out` (script ghi nối tiếp). Chuỗi dưới tạo đủ 14 lượt, cùng 55.000 ảnh train; xem quy trình chọn cấu hình ở [báo cáo](report.md).

```powershell
.\.venv\Scripts\python.exe -X utf8 run_all.py --models raw_mlp cnn --seeds 0 1 2 --shuffle-models raw_mlp cnn --out results_reproduced.csv
.\.venv\Scripts\python.exe -X utf8 train.py --model cnn --augment 2 --seed 0 --out results_reproduced.csv
.\.venv\Scripts\python.exe -X utf8 train.py --model cnn --bn --seed 0 --out results_reproduced.csv
.\.venv\Scripts\python.exe -X utf8 train.py --model lstm --seed 0 --out results_reproduced.csv
.\.venv\Scripts\python.exe -X utf8 train.py --model mamba --seed 0 --out results_reproduced.csv
.\.venv\Scripts\python.exe -X utf8 run_all.py --models cnn --augment 2 --seeds 1 2 --out results_reproduced.csv
```

Lệnh đã dùng cho bonus:

```powershell
.\.venv\Scripts\python.exe -X utf8 diffuse.py --epochs 3 --T 200 --seed 0 --device cuda --eta 1
```

Lệnh bonus ghi đè ảnh và checkpoint, đồng thời nối thêm ba dòng vào `diffusion.csv`; chỉ dùng khi chủ động chạy lại. Checkpoint `tiny_unet.pt`, môi trường `.venv/` và dữ liệu `data/` giữ trên máy, đã được `.gitignore` loại khỏi bài nộp.
