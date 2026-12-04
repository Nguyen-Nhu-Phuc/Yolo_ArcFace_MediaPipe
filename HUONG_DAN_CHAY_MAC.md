# Hướng dẫn chạy dự án trên máy Mac (từ file zip)

Yêu cầu: macOS · Python 3.12 · Internet lần đầu · ổ trống khoảng 3–5 GB.

## Bước 1 — Giải nén file zip

Chép `LuanVan-chay.zip` sang Mac → giải nén (double-click) hoặc:

```bash
cd ~/Desktop
unzip LuanVan-chay.zip -d LuanVan
cd LuanVan
```

Phải thấy: `app.py`, `cai_dat.sh`, `chay.sh`, `models/`, `data/`, `.env`

Nếu macOS chặn file tải về:

```bash
xattr -dr com.apple.quarantine ~/Desktop/LuanVan
```

## Bước 2 — Kiểm tra / cài Python 3.12

```bash
python3.12 --version
```

Nếu chưa có:

```bash
brew install python@3.12
```

Mở Terminal mới, kiểm tra lại. Nếu sau này cài thư viện lỗi thiếu compiler:

```bash
xcode-select --install
```

## Bước 3 — Cài thư viện (chỉ làm một lần)

```bash
cd ~/Desktop/LuanVan
chmod +x cai_dat.sh chay.sh
./cai_dat.sh
```

- `chmod +x …` — cấp quyền chạy cho 2 script (tránh lỗi Permission denied).
- `./cai_dat.sh` — tạo `.venv` và cài thư viện trong `requirements.txt`.
- Lần đầu khoảng **10–30 phút**, cần Internet.
- Khi xong sẽ báo kiểu: `Cai dat xong. Chay: ./chay.sh`

Gộp một dòng cũng được: `chmod +x cai_dat.sh chay.sh && ./cai_dat.sh`  
(`&&` = bước trước OK mới chạy bước sau.)

## Bước 4 — Chạy ứng dụng

```bash
./chay.sh
```

Mở trình duyệt: **http://127.0.0.1:5000**

Đổi cổng: `./chay.sh --port 5001`  
Dừng: `Ctrl+C`

## Bước 5 — Dùng trên giao diện

1. Bấm **Tải video lên**, hoặc
2. Dán đường dẫn file / `rtsp://…` rồi **Kết nối**
3. Cần báo cáo thì bấm **Xuất Excel**

Ứng dụng không mở webcam Mac. Camera IP dùng tab **Camera**.

## Mỗi lần mở lại (đã cài xong)

```bash
cd ~/Desktop/LuanVan
./chay.sh
```

Không cần chạy lại Bước 3 trừ khi xóa `.venv`, đổi máy, hoặc cập nhật `requirements.txt`.

## Checklist nhanh

- [ ] Giải nén xong, có `app.py` + models + gallery `.npz`
- [ ] `python3.12 --version` OK
- [ ] Đã chạy `chmod +x` và `./cai_dat.sh` thành công
- [ ] `./chay.sh` → vào được http://127.0.0.1:5000

## Lỗi thường gặp: `CERTIFICATE_VERIFY_FAILED` / MongoDB

Trên một số Mac, Python thiếu chứng chỉ SSL khi nối MongoDB Atlas.

**Cách xử lý (bản đã sửa trong code):** cập nhật file `core/db.py` (dùng `certifi`) rồi chạy lại:

```bash
cd ~/Downloads/LuanVan-chay\ \(1\)   # đổi đúng thư mục của bạn
source .venv/bin/activate
pip install -U certifi
./chay.sh
```

Nếu vẫn lỗi MongoDB, app sẽ **chạy local** (phân tích video vẫn dùng được).  
Muốn dùng MongoDB chắc chắn hơn, cài chứng chỉ hệ thống (Python.org) hoặc kiểm tra mạng/firewall.
