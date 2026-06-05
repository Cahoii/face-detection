# Face Detection & Recognition (GPU Accelerated)

Hệ thống phát hiện (YuNet) và nhận diện (SFace) khuôn mặt thời gian thực bằng Python, được tối ưu hóa tăng tốc phần cứng qua GPU bằng OpenCL và tích hợp bộ bám vết khuôn mặt (Face Tracker) để đạt tốc độ mượt mà từ 30 - 60+ FPS.

---

## 🛠 Cài đặt

1. **Khởi tạo môi trường ảo Python và kích hoạt:**

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. **Cập nhật pip và cài đặt thư viện:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 🚀 Hướng dẫn sử dụng

### Bước 1: Tải các mô hình ONNX

Chạy script để tự động tải các mô hình YuNet và SFace chính thức từ OpenCV Zoo:

```powershell
python download_models.py
```

### Bước 2: Đăng ký khuôn mặt mới

Chạy chương trình đăng ký khuôn mặt để chụp ảnh mẫu:

```powershell
python face_detection.py
```

- Nhập tên khi có yêu cầu.
- Nhìn thẳng camera và nhấn phím **`S`** vài lần ở các góc mặt khác nhau để lưu mẫu ảnh.
- Nhấn phím **`Q`** để đóng camera và lưu dữ liệu.

### Bước 3: Nhận diện khuôn mặt thời gian thực

Chạy chương trình nhận diện:

```powershell
python recognize_faces.py
```

- Hệ thống sẽ nạp dữ liệu tức thì (< 5ms) từ bộ nhớ đệm cache và mở camera.
- Nhấn phím **`Q`** để thoát chương trình.

---

## 🔒 Bảo mật & Lưu trữ cục bộ

- Ảnh khuôn mặt được lưu cục bộ trong thư mục `data/raw_faces/`.
- Các vector đặc trưng được mã hóa và lưu tại `data/face_cache.pkl`.
- Cả hai thư mục trên đã được cấu hình trong `.gitignore` để đảm bảo quyền riêng tư, tránh bị đẩy lên GitHub.
