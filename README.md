# Nhóm 22 — Ghép ảnh panorama bằng CUDA

Đồ án CSC14120 — Lập trình song song. Chương trình ghép hai ảnh RGB có vùng chồng lấp thành một panorama. Pipeline gồm sáu bước: chuyển mức xám và lọc Gaussian, phát hiện điểm đặc trưng FAST, mô tả BRIEF, đối sánh Hamming, ước lượng homography bằng RANSAC, và biến đổi hình học kết hợp hòa trộn ảnh.

Xem [notebook báo cáo Final](notebooks/Group22_Final.ipynb) để đọc phương pháp, kết quả kiểm chứng, bảng thời gian, biểu đồ tăng tốc và ảnh ghép. Notebook lưu sẵn kết quả từ phiên Colab Tesla T4.

## Thành viên

| Thành viên | MSSV | Đóng góp chính |
| --- | --- | --- |
| Trần Nguyễn Minh Quân | 23120342 | Backend tuần tự và backend CUDA V1 cho ba bước đối sánh, homography và warp/blend. |
| Vũ Trần Phúc | 23120333 | Frontend V0, chuẩn hóa thứ tự keypoint và mẫu BRIEF, tối ưu miền tìm đường nối ở V2. |
| Nguyễn Hữu Khánh Hưng | 23120271 | Chuẩn bị dữ liệu, triển khai CUDA frontend V1 và tích hợp pipeline, xây dựng CLI và công cụ kiểm chứng, tối ưu D2H ở V3, tổng hợp benchmark và báo cáo. |

## Các phiên bản

| `--version` | Triển khai | Điểm vào |
| --- | --- | --- |
| `0` | Sáu bước chạy tuần tự trên CPU. Dùng làm mốc đối chiếu. | [`v0.cu`](src/versions/v0.cu) |
| `1` | Sáu bước xử lý ảnh chạy trên GPU. Khi bật seam, miền tìm đường nối bao phủ toàn bộ chiều rộng canvas. Panorama được sao chép về RAM pageable. | [`v1.cu`](src/versions/v1.cu) |
| `2` | Kế thừa V1 và thu hẹp miền tìm đường nối vào dải cột có thể thuộc ảnh A. Các ca dùng feather giữ nguyên luồng xử lý. | [`v2.cu`](src/versions/v2.cu) |
| `3` | Kế thừa V2, sao chép panorama về RAM ghim trang và tái sử dụng buffer giữa các lượt đo nếu còn đủ dung lượng. | [`v3.cu`](src/versions/v3.cu) |

## Môi trường

| Chế độ | Yêu cầu |
| --- | --- |
| V0 trên CPU | Python 3 và `g++` hỗ trợ C++14. Trên Windows, thêm `g++` vào `PATH`. |
| V1–V3 trên GPU | GPU NVIDIA, driver tương thích với CUDA Toolkit, `nvcc` và trình biên dịch host hỗ trợ C++17. Cấu hình đã chạy benchmark là Tesla T4 với 15 GiB VRAM, CUDA Toolkit 13.0 (`nvcc` 13.0.88), kiến trúc `sm_75`. |
| Benchmark và notebook | Cài thư viện Python trong [`requirements.txt`](requirements.txt). Notebook Colab cũng cài các thư viện còn thiếu mà nó sử dụng. GNU Make dùng cho kiểm thử backend. Nsight Systems (`nsys`) dùng để thu trace CUDA. |

Dung lượng RAM và VRAM sử dụng tăng theo kích thước ảnh đầu vào và canvas đầu ra. CUDA Toolkit cung cấp CUB cho bước sắp xếp keypoint. Mã nguồn đính kèm thư viện stb để đọc và ghi ảnh.

## Dữ liệu

Lấy ảnh từ [Google Drive của nhóm](https://drive.google.com/drive/folders/1KEfstxQ1an5bEngfaHfXl9wIdbXWo2wF?usp=sharing). Nếu dùng `Group22_Final_Dataset.zip`, giải nén vào thư mục dự án để `dataset/` nằm cùng cấp với `src/` và `tools/`.

- `dataset/raw/` chứa bốn cặp ảnh gốc, đặt tên theo mẫu `indoor_left.<ext>`, `outdoor_left.<ext>`, `custom_left.<ext>`, `challenging_left.<ext>` và các tệp `right` tương ứng.
- `dataset/prepared/` chứa bốn cặp ở mỗi kích thước `small` (1280 × 720), `medium` (1920 × 1080) và `large` (3840 × 2160). `manifest.json` ghi nguồn, SHA-256, vùng crop và kích thước.
- `dataset/synthetic/` chứa cặp ảnh tổng hợp được tạo từ hai vùng crop của cùng một ảnh và ma trận tịnh tiến chuẩn `H_ground_truth.txt`. Phép kiểm chứng dùng chiều ánh xạ **ảnh phải B → ảnh trái A**.

Nếu chỉ có ảnh gốc, đặt chúng vào `dataset/raw/`, giữ `dataset/synthetic/synthetic_GT.HEIC` đi kèm mã nguồn và chạy từ thư mục gốc của dự án.

```bash
python -m pip install -r requirements.txt
python tools/prepare_dataset.py
```

Nếu chỉ cần tạo một cặp tổng hợp để thử chương trình, dùng `python tools/prepare_dataset.py --synthetic-only --procedural-synthetic`. Benchmark trong báo cáo dùng bộ dữ liệu đã chuẩn bị kèm theo dự án.

## Chạy báo cáo trên Google Colab

1. Giải nén `Group22_Final_Inputs.zip` vào `/content/image-stitching`. Thư mục đích cần có `src/`, `tools/`, `dataset/` và `notebooks/`.
2. Mở [Group22_Final.ipynb](notebooks/Group22_Final.ipynb) trong Colab, chọn **Runtime → Change runtime type → GPU** rồi **Run all**.
3. Với thư mục khác, đặt `PROJECT_DIR` trong ô thiết lập thành thư mục chứa `src/` và `tools/`. Nếu giải nén dataset riêng, đặt `DATASET_DIR` thành thư mục chứa trực tiếp `prepared/` và `synthetic/`. Nếu dùng Drive, kết nối Drive trước khi chọn đường dẫn.

Notebook sao chép mã và dữ liệu vào thư mục làm việc dưới `/content`, tự nhận diện kiến trúc GPU và biên dịch một binary cho cả bốn phiên bản. Ô cuối ghi `/content/Group22_Final_Results_<timestamp>.zip` gồm ảnh, timing CSV, báo cáo kiểm chứng, log và trace khi runtime có `nsys`.

## Biên dịch và chạy bằng dòng lệnh

Chạy các lệnh sau từ thư mục gốc của dự án. Chọn một cấu hình biên dịch.

```bash
# CPU, hỗ trợ V0
python tools/build.py --cpu

# CUDA, hỗ trợ V0–V3. sm_75 là kiến trúc của Tesla T4.
python tools/build.py --cuda --arch sm_75
```

Thay `sm_75` bằng kiến trúc tương ứng khi chạy trên GPU khác. Bản CUDA bật `--fmad=false` để hạn chế sai lệch số học khi đối chiếu với V0. Nếu dùng Makefile trên Linux, chạy `make -C src cpu` hoặc `make -C src cuda CUDA_ARCH=sm_75`. Binary do Makefile tạo nằm ở `src/stitch`, còn `tools/build.py` tạo `stitch` hoặc `stitch.exe` ở thư mục gốc.

### Ví dụ Linux hoặc Colab

```bash
mkdir -p outputs/example
./stitch dataset/prepared/medium/site1_indoor_left.png \
    dataset/prepared/medium/site1_indoor_right.png outputs/example/panorama.png \
    --version 0 --runs 5 --warmup 1 \
    --save-h outputs/example/H.txt --timings-csv outputs/example/timing.csv
```

### Ví dụ Windows PowerShell

```powershell
New-Item -ItemType Directory -Force outputs/example | Out-Null
.\stitch.exe dataset/prepared/medium/site1_indoor_left.png dataset/prepared/medium/site1_indoor_right.png outputs/example/panorama.png --version 0 --runs 5 --warmup 1 --save-h outputs/example/H.txt --timings-csv outputs/example/timing.csv
```

Đổi `--version` thành `1`, `2` hoặc `3` khi đã biên dịch bản CUDA. CLI mặc định đo 5 lượt và warmup 0 lượt. Có thể dùng `--dump-dir <thư_mục>` để lưu ảnh làm mượt, keypoint, descriptor, match, inlier, homography và dữ liệu hòa trộn từ một lượt riêng ngoài timing. Tạo trước thư mục đầu ra và thư mục dump nếu dùng.

## Kiểm chứng và đo hiệu năng

Với binary CUDA ở thư mục gốc, chạy bộ kiểm thử và benchmark trên cùng máy, cùng dữ liệu và cùng cấu hình warmup.

```bash
make -C src test-backend CUDA_ARCH=sm_75
./src/test_backend --check-errors
./src/test_backend --check-compact-seam
./src/test_backend --check-pinned-panorama

for version in 0 1 2 3; do
    python tools/benchmark.py --version "$version" --runs 5 --warmup 1 || exit 1
done

python tools/verify_v1.py --reference 0 --candidate 1 --report outputs_v1/verify_0_1.json
python tools/verify_v1.py --reference 0 --candidate 2 --report outputs_v2/verify_0_2.json
python tools/verify_v1.py --reference 1 --candidate 2 --report outputs_v2/verify_1_2.json
python tools/verify_v1.py --reference 0 --candidate 3 --report outputs_v3/verify_0_3.json
python tools/verify_v1.py --reference 2 --candidate 3 --report outputs_v3/verify_2_3.json
```

`benchmark.py` chạy 12 cấu hình ảnh thật và một cặp synthetic cho mỗi phiên bản. `verify_v1.py` đối chiếu dữ liệu trung gian, homography và pixel đầu ra, đồng thời kiểm tra xử lý ca descriptor rỗng. Đường chạy xuất dữ liệu trung gian của V3 dùng RAM pageable. `check-pinned-panorama` kiểm tra riêng việc dùng RAM ghim trang, tái sử dụng buffer và bảo toàn pixel.

`total_pipeline_ms` đo từ hai ảnh RGB trong RAM tới panorama sẵn sàng trong RAM, bao gồm truyền ảnh từ host sang device (H2D) và truyền panorama về host (D2H) cho các bản GPU. Đọc và ghi tệp nằm ngoài thời gian này. Speedup của Vx so với V0 là thời gian V0 chia cho thời gian Vx trên cùng cấu hình đầu vào. Trace Nsight cung cấp số đo riêng cho các kernel và thao tác truyền dữ liệu.

## Kết quả đầu ra

| Khi chạy | Kết quả |
| --- | --- |
| CLI | Panorama PNG hoặc JPEG. Ví dụ trên sinh thêm `H.txt` và `timing.csv` theo từng lượt đo. |
| Benchmark | `outputs_v0/` đến `outputs_v3/` chứa panorama, ma trận H, CSV, log, `summary.json` và `timings_summary.csv`. |
| Kiểm chứng | Báo cáo JSON theo từng ca khi có `--report`, kèm chẩn đoán khi sai lệch hoặc lỗi. |
| Notebook Final | Bảng timing, speedup, gallery ảnh, minh họa ca thất bại và gói ZIP kết quả thực nghiệm. |

## Cấu trúc mã nguồn và tài liệu

- `src/app/` xử lý CLI, đọc ghi ảnh và xuất timing. `src/versions/` chọn pipeline theo số phiên bản.
- `src/core/` giữ kiểu dữ liệu, cấu hình, toán và kiểm tra dùng chung. `src/cpu/` triển khai V0.
- `src/cuda/` chứa frontend, matching, homography và warp/blend dùng chung cho V1–V3. `src/tests/` chứa các kiểm thử backend CUDA.
- `src/third_party/` chứa thư viện stb. `tools/` chứa công cụ build, chuẩn bị dữ liệu, đo hiệu năng, kiểm chứng và đóng gói.
- `notebooks/` chứa báo cáo Final. Trong repo, `notebooks/experiments/` lưu notebook Midterm và thí nghiệm V2. [`team.json`](team.json) ghi thông tin nhóm và nguồn dữ liệu.

## Đóng gói và trình bày

Từ thư mục gốc, đặt gói dữ liệu tại `dist/Group22_Final_Dataset.zip`, sau đó chạy lệnh dưới đây để tạo `dist/Group22_Final_Inputs.zip` từ mã nguồn, notebook và dữ liệu hiện tại.

```bash
python tools/package_final_inputs.py
```

Bản PDF lưu trữ có tên `Group22_Final_Report.pdf`. Video thuyết trình cần dùng liên kết YouTube ở chế độ **Không công khai (Unlisted)**. Liên kết video đang chờ nhóm bổ sung vào README và notebook.
