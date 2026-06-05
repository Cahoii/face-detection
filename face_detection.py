import cv2
import os
import sys
import threading
import time
from datetime import datetime

# Cấu hình encoding utf-8 cho terminal để hiển thị tiếng Việt không bị lỗi
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Lớp đọc Webcam đa luồng (Multi-threaded) để loại bỏ độ trễ do camera chờ chụp


class WebcamVideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        # Thiết lập các tham số camera tối ưu
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.stream.set(cv2.CAP_PROP_FPS, 30)

        self.ret, self.frame = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return
            ret, frame = self.stream.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            time.sleep(0.005)  # Giảm tải CPU cho luồng phụ

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return self.ret, None

    def release(self):
        self.stopped = True
        # Đợi một chút để luồng phụ dừng hẳn
        time.sleep(0.1)
        self.stream.release()


# Yêu cầu nhập tên người dùng
person_name = input("Nhập tên người cần lưu khuôn mặt: ").strip()

if person_name == "":
    print("Tên không được để trống")
    exit()

SAVE_DIR = f"data/raw_faces/{person_name}"
os.makedirs(SAVE_DIR, exist_ok=True)

# Đảm bảo các mô hình ONNX đã tải xuống
MODEL_PATH = "data/models/face_detection_yunet_2023mar.onnx"
if not os.path.exists(MODEL_PATH):
    import download_models
    download_models.ensure_models()

# Khởi động webcam đa luồng
vs = WebcamVideoStream(0).start()
time.sleep(1.0)  # Đợi camera ổn định

print("Đang khởi tạo mô hình...")

# Đọc thử 1 frame để lấy kích thước hình ảnh
ret, frame = vs.read()
if not ret or frame is None:
    print("Không thể đọc từ webcam. Hãy kiểm tra kết nối camera.")
    vs.release()
    exit()

h_frame, w_frame = frame.shape[:2]

# Khởi tạo bộ phát hiện khuôn mặt YuNet của OpenCV
try:
    detector = cv2.FaceDetectorYN.create(
        model=MODEL_PATH,
        config="",
        input_size=(w_frame, h_frame),
        score_threshold=0.8,
        nms_threshold=0.3,
        top_k=5000,
        backend_id=cv2.dnn.DNN_BACKEND_DEFAULT,
        # Kích hoạt OpenCL để chạy trên iGPU Radeon 780M
        target_id=cv2.dnn.DNN_TARGET_OPENCL
    )
    print("-> Khởi tạo YuNet với tăng tốc GPU (OpenCL) thành công!")
except Exception as e:
    print(f"-> Không thể sử dụng OpenCL GPU ({e}). Tự động chuyển về CPU.")
    detector = cv2.FaceDetectorYN.create(
        model=MODEL_PATH,
        config="",
        input_size=(w_frame, h_frame),
        score_threshold=0.8,
        nms_threshold=0.3,
        top_k=5000
    )

print("\n--- HƯỚNG DẪN SỬ DỤNG ---")
print("Nhấn phím 's' để chụp ảnh và lưu khuôn mặt")
print("Nhấn phím 'q' để hoàn thành và thoát")
print("---------------------------\n")


def get_start_count(save_dir, name):
    max_idx = 0
    if os.path.exists(save_dir):
        for filename in os.listdir(save_dir):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                name_part = filename.rsplit('.', 1)[0]
                parts = name_part.rsplit('_', 1)
                if len(parts) == 2 and parts[0] == name:
                    try:
                        idx = int(parts[1])
                        if idx > max_idx:
                            max_idx = idx
                    except ValueError:
                        pass
    return max_idx


count = get_start_count(SAVE_DIR, person_name)
if count > 0:
    print(
        f"-> Tim thay {count} anh cu cua '{person_name}'. Chup tiep theo se luu tu chi so: {count + 1}\n")
else:
    print(f"-> Khong tim thay anh cu. Bat dau luu tu chi so: 1\n")

# Khởi tạo cửa sổ hiển thị có thể co giãn tự do
# cv2.namedWindow("Register Face - YuNet GPU", cv2.WINDOW_NORMAL)

while True:
    ret, frame = vs.read()

    if not ret or frame is None:
        print("Không đọc được frame từ webcam")
        break

    # Lật ảnh như gương cho tự nhiên
    frame = cv2.flip(frame, 1)

    # Đưa vào mô hình YuNet phát hiện khuôn mặt
    retval, faces = detector.detect(frame)

    num_faces = 0 if faces is None else len(faces)

    # 1. Vẽ các khuôn mặt phát hiện được
    if faces is not None:
        for face in faces:
            # 4 phần tử đầu tiên là bounding box: x, y, w, h
            x, y, w, h = face[0:4].astype(int)

            # Màu xanh lá tươi cho khung công nghệ
            color = (100, 220, 80)  # BGR

            # Bounding box mảnh
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)

            # Vẽ 4 góc bo công nghệ đậm hơn (corner brackets)
            corner_len = min(15, int(w * 0.15))
            thickness = 3
            # Góc trên bên trái
            cv2.line(frame, (x, y), (x + corner_len, y), color, thickness)
            cv2.line(frame, (x, y), (x, y + corner_len), color, thickness)
            # Góc trên bên phải
            cv2.line(frame, (x + w, y),
                     (x + w - corner_len, y), color, thickness)
            cv2.line(frame, (x + w, y), (x + w, y +
                     corner_len), color, thickness)
            # Góc dưới bên trái
            cv2.line(frame, (x, y + h),
                     (x + corner_len, y + h), color, thickness)
            cv2.line(frame, (x, y + h), (x, y + h -
                     corner_len), color, thickness)
            # Góc dưới bên phải
            cv2.line(frame, (x + w, y + h),
                     (x + w - corner_len, y + h), color, thickness)
            cv2.line(frame, (x + w, y + h), (x + w, y +
                     h - corner_len), color, thickness)

            # Nhãn tên phía trên khuôn mặt
            cv2.putText(
                frame,
                person_name,
                (x + 5, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA
            )

    # 2. Hiển thị thanh HUD chuyên nghiệp (Semi-transparent HUD)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w_frame, 45), (30, 30, 30), cv2.FILLED)
    cv2.rectangle(overlay, (0, h_frame - 40),
                  (w_frame, h_frame), (30, 30, 30), cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # In văn bản HUD không dấu
    cv2.putText(
        frame,
        f"DANG KY: {person_name} | Da luu: {count} anh | Phat hien: {num_faces}",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        "Nhan [S] de chup & luu  |  Nhan [Q] de hoan thanh",
        (15, h_frame - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.imshow("Register Face - YuNet GPU", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("s"):
        if num_faces == 0:
            print("Không phát hiện thấy khuôn mặt nào để lưu")
        else:
            # Lưu lại tất cả các khuôn mặt được phát hiện trong khung hình
            for face in faces:
                x, y, w, h = face[0:4].astype(int)

                # Tránh cắt ảnh ra ngoài biên giới hạn
                x_start = max(0, x)
                y_start = max(0, y)
                x_end = min(x + w, w_frame)
                y_end = min(y + h, h_frame)

                face_img = frame[y_start:y_end, x_start:x_end]

                count += 1
                filename = f"{person_name}_{count}.jpg"
                filepath = os.path.join(SAVE_DIR, filename)

                cv2.imwrite(filepath, face_img)
                print(f"Đã lưu khuôn mặt vào file: {filepath}")

vs.release()
cv2.destroyAllWindows()
