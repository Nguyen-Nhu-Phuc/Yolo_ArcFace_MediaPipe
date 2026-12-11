# Điểm danh và quan sát hành vi trong lớp

Ứng dụng FastAPI phân tích video lớp học từ tệp hoặc camera RTSP. YOLOv12 phát hiện người, ByteTrack theo dõi từng người, YOLO11-pose trích xuất keypoint và ArcFace (InsightFace) đối chiếu với gallery đã đăng ký. Dashboard nhận kết quả qua WebSocket và hỗ trợ xuất báo cáo Excel.

ERNU tổng hợp hành vi quan sát được theo bối cảnh hoạt động. Kết quả phụ thuộc vào độ bao phủ của video và cần được giáo viên đối chiếu khi đánh giá học sinh.

## Cài đặt và chạy

Dùng Python 3.12. Chạy các lệnh từ thư mục chứa `app.py`. Lần đầu cần Internet để cài thư viện và tải trọng số còn thiếu.

**macOS hoặc Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Sau khi kích hoạt môi trường, cài thư viện:

```bash
python -m pip install "ultralytics>=8.3.78" "opencv-python>=4.8.0" "fastapi>=0.110.0" "uvicorn>=0.27.0" "python-multipart>=0.0.9" "torch>=2.0.0" "numpy>=1.24.0" "pillow>=10.0.0" "insightface>=0.7.3" "onnxruntime>=1.16.0" "easyocr>=1.7.0" "openpyxl>=3.1.0" "websockets>=12.0" "imageio-ffmpeg>=0.4.9" "pymongo>=4.6.0" "certifi>=2024.0.0"
```

Kiểm tra các tệp ứng dụng cần để khởi động:

| Tệp | Cách chuẩn bị |
| --- | --- |
| `models/yolo12_classroom/best.pt` | Trọng số YOLOv12 đã huấn luyện cho lớp học, có sẵn trong repo. |
| `models/yolo11n-pose.pt` | Trọng số YOLO11-pose. Nếu thiếu, chạy `python -c "from ultralytics import YOLO; YOLO('yolo11n-pose.pt')"` rồi chuyển tệp tải về vào `models/`. |
| Gallery ArcFace `.npz` | Dùng gallery của lớp đã được cấp quyền truy cập. Bản dữ liệu lớp 07 hiện dùng `data/classroom-faces-lop07/arcface_gallery.npz`. Có thể dựng gallery từ bộ ảnh đã chuẩn bị bằng công cụ trong `tools/`. |

InsightFace và EasyOCR có thể tải trọng số bổ sung vào bộ nhớ đệm ở lần chạy đầu.

```bash
python app.py
```

Mở [http://127.0.0.1:5000](http://127.0.0.1:5000). Nếu cổng 5000 đang bận, chạy `python app.py --port 5001` và mở [http://127.0.0.1:5001](http://127.0.0.1:5001). Dừng máy chủ bằng `Ctrl+C`.

Chọn lớp, tải video hoặc nhập nguồn RTSP, rồi bấm **Kết nối** khi cần. Kết quả Excel có thể tải từ trang phân tích hoặc tab **Báo cáo Excel**.

## Cấu hình

Đặt các biến sau trong môi trường trước khi chạy `app.py`:

| Biến | Công dụng |
| --- | --- |
| `YOLO_MODEL_PATH` | Đường dẫn trọng số phát hiện người tùy chỉnh. |
| `POSE_MODEL` | Đường dẫn trọng số pose tùy chỉnh. |
| `CLASSROOM_FACES_DIR` | Thư mục ảnh và danh sách của lớp. |
| `ARCFACE_MODEL_DIR` | Thư mục chứa `gallery.npz` và `meta.json`. |
| `ERNU_RULES_PATH` | Đường dẫn bộ quy tắc ERNU. Mặc định là [config/ernu_rules_v1.json](config/ernu_rules_v1.json). |
| `RECORD_KEYPOINTS` | Đặt bằng `0` để tắt lưu nhật ký keypoint. |

Ứng dụng dùng lưu trữ cục bộ theo mặc định. Khi cần MongoDB, sao chép [`.env.example`](.env.example) thành `.env` rồi điền `MONGODB_URI` và `MONGODB_DB`.

## Cấu trúc dự án

| Đường dẫn | Nội dung |
| --- | --- |
| `app.py` | Điểm khởi chạy FastAPI, API và WebSocket. |
| `core/` | Xử lý video, theo dõi danh tính, luật hành vi, điểm danh và báo cáo. |
| `templates/` | Dashboard và giao diện quản trị. |
| `config/` | Quy tắc ERNU dùng khi chạy ứng dụng. |
| `models/`, `data/` | Trọng số, gallery và dữ liệu đầu vào. |
| `tools/`, `evidence/` | Công cụ đánh giá, cấu hình và kết quả thực nghiệm đã lưu. |
| `static/uploads/`, `logs/`, `reports/` | Tệp tải lên tạm thời, nhật ký và báo cáo cục bộ. |

## Kiểm thử và công cụ

```bash
python -m tools.run_stage1_tests --out logs/stage1_unit_results.json
python -m tools.export_arcface_model --help
python -m tools.eval_arcface --help
python -m tools.eval_behavior --help
```

Dữ liệu lớp, ảnh khuôn mặt, embedding và thông tin camera cần được giữ trong phạm vi được cấp quyền. Quy tắc trong `.gitignore` áp dụng khi thêm tệp mới vào Git. Những tệp đã được Git theo dõi cần được xem xét riêng trước khi chia sẻ repo.
