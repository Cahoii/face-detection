import pickle
import cv2
import os
import sys
import numpy as np
import threading
import time

# Cấu hình encoding utf-8 cho terminal để hiển thị tiếng Việt không bị lỗi
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ==============================
# CONFIG
# ==============================
KNOWN_FACES_DIR = "data/raw_faces"
MODEL_DET = "data/models/face_detection_yunet_2023mar.onnx"
MODEL_REC = "data/models/face_recognition_sface_2021dec.onnx"

# Ngưỡng nhận diện Cosine Similarity đối với mô hình SFace
COSINE_THRESHOLD = 0.50

# Tỉ lệ giảm kích thước ảnh để tăng tốc phát hiện khuôn mặt
FRAME_RESIZE_SCALE = 0.5

# Số khung hình duy trì kết quả nhận diện trước khi chạy lại mô hình nhận dạng SFace (giúp giảm tải CPU)
RE_RECOGNITION_INTERVAL = 10

# Đảm bảo các mô hình ONNX đã được tải xuống
if not os.path.exists(MODEL_DET) or not os.path.exists(MODEL_REC):
    import download_models
    download_models.ensure_models()

# ==============================
# CLASS WEBCAM VIDEO STREAM (ĐA LUỒNG)
# ==============================


class WebcamVideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        # Thiết lập các cấu hình camera tối ưu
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
        time.sleep(0.1)
        self.stream.release()

# ==============================
# CLASS FACE TRACKER (BỘ BÁM VẾT)
# ==============================


class FaceTracker:
    def __init__(self):
        self.tracked_faces = []

    def update(self, current_faces, frame, recognizer, known_face_features, known_face_names, cosine_threshold):
        if current_faces is None or len(current_faces) == 0:
            self.tracked_faces = []
            return []

        updated_faces = []

        for cur_face in current_faces:
            cur_box = cur_face[0:4].astype(int)
            cur_x, cur_y, cur_w, cur_h = cur_box
            cur_cx = cur_x + cur_w / 2
            cur_cy = cur_y + cur_h / 2

            best_match = None
            min_dist = float('inf')

            for prev_face in self.tracked_faces:
                prev_x, prev_y, prev_w, prev_h = prev_face["box"]
                prev_cx = prev_x + prev_w / 2
                prev_cy = prev_y + prev_h / 2

                dist = np.sqrt((cur_cx - prev_cx)**2 + (cur_cy - prev_cy)**2)
                threshold = (cur_w + prev_w) / 2 * 0.8

                if dist < threshold and dist < min_dist:
                    min_dist = dist
                    best_match = prev_face

            if best_match is not None:
                frames_since = best_match["frames_since_recognition"] + 1
                name = best_match["name"]
                score = best_match["score"]

                if frames_since >= RE_RECOGNITION_INTERVAL:
                    aligned_face = recognizer.alignCrop(frame, cur_face)
                    face_feature = recognizer.feature(aligned_face)

                    best_match_idx = -1
                    best_score = -1.0
                    for idx, known_feat in enumerate(known_face_features):
                        s = recognizer.match(
                            face_feature, known_feat, cv2.FaceRecognizerSF_FR_COSINE)
                        if s > best_score:
                            best_score = s
                            best_match_idx = idx

                    if best_score >= cosine_threshold:
                        name = known_face_names[best_match_idx]
                        score = best_score
                    else:
                        name = "Unknown"
                        score = best_score
                    frames_since = 0

                updated_faces.append({
                    "box": cur_box,
                    "face_data": cur_face,
                    "name": name,
                    "score": score,
                    "frames_since_recognition": frames_since
                })
            else:
                aligned_face = recognizer.alignCrop(frame, cur_face)
                face_feature = recognizer.feature(aligned_face)

                best_match_idx = -1
                best_score = -1.0
                for idx, known_feat in enumerate(known_face_features):
                    s = recognizer.match(
                        face_feature, known_feat, cv2.FaceRecognizerSF_FR_COSINE)
                    if s > best_score:
                        best_score = s
                        best_match_idx = idx

                if best_score >= cosine_threshold:
                    name = known_face_names[best_match_idx]
                    score = best_score
                else:
                    name = "Unknown"
                    score = best_score

                updated_faces.append({
                    "box": cur_box,
                    "face_data": cur_face,
                    "name": name,
                    "score": score,
                    "frames_since_recognition": 0
                })

        self.tracked_faces = updated_faces
        return updated_faces


# ==============================
# LOAD KNOWN FACES (WITH CACHE & AUGMENTATION)
# ==============================

CACHE_FILE = "data/face_cache.pkl"
known_face_features = []
known_face_names = []

print("Đang tải cơ sở dữ liệu khuôn mặt...")

if not os.path.exists(KNOWN_FACES_DIR):
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Khởi tạo mô hình SFace để trích xuất đặc trưng
recognizer = cv2.FaceRecognizerSF.create(MODEL_REC, "")

# Tải cache cũ nếu tồn tại
cache = {}
if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, 'rb') as f:
            cache = pickle.load(f)
        print("-> Đã tải bộ nhớ đệm cache khuôn mặt.")
    except Exception as e:
        print(f"-> Không thể đọc file cache ({e}). Sẽ nạp lại từ đầu.")
        cache = {}

current_cache = {}
cache_updated = False

for person_name in os.listdir(KNOWN_FACES_DIR):
    person_dir = os.path.join(KNOWN_FACES_DIR, person_name)

    if not os.path.isdir(person_dir):
        continue

    print(f"-> Đang nạp ảnh của: {person_name}")

    for filename in os.listdir(person_dir):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(person_dir, filename)

        # Lấy thời gian sửa đổi file để kiểm tra tính cập nhật của cache
        try:
            mtime = os.path.getmtime(image_path)
        except Exception:
            mtime = 0.0

        # Kiểm tra xem có thể dùng cache mới không (cần có trường "features" dạng danh sách và đúng số lượng biến thể mong muốn)
        # Ở đây chúng ta nâng lên 13 biến thể, nếu cache cũ có số lượng khác, ta sẽ ép tải lại
        if image_path in cache and cache[image_path]["mtime"] == mtime and cache[image_path]["name"] == person_name and "features" in cache[image_path] and len(cache[image_path]["features"]) == 13:
            features = cache[image_path]["features"]
            current_cache[image_path] = cache[image_path]
            print(f"   [Cache] {filename} (Nạp thành công 13 biến thể)")
        else:
            # Nếu không có cache hoặc ảnh bị thay đổi, thực hiện trích xuất & tăng cường mới từ đầu
            img = cv2.imread(image_path)
            if img is None:
                print(f"   [Cảnh báo] Không thể đọc ảnh: {image_path}")
                continue

            h_img, w_img = img.shape[:2]

            # Khởi tạo bộ phát hiện khuôn mặt tạm thời cho ảnh nhỏ
            temp_detector = cv2.FaceDetectorYN.create(
                model=MODEL_DET,
                config="",
                input_size=(w_img, h_img),
                score_threshold=0.5
            )

            retval, faces = temp_detector.detect(img)

            if faces is not None and len(faces) > 0:
                aligned_face = recognizer.alignCrop(img, faces[0])
            else:
                aligned_face = cv2.resize(img, (112, 112))

            # Thực hiện Tăng cường dữ liệu (Data Augmentation) trên ảnh 112x112 đã căn chỉnh
            features = []

            # 1. Ảnh gốc
            features.append(recognizer.feature(aligned_face))

            # 2. Thiếu sáng (Giảm độ sáng 40%) - giúp nhận diện trong phòng tối
            dark_face = cv2.convertScaleAbs(aligned_face, alpha=0.6, beta=0)
            features.append(recognizer.feature(dark_face))

            # 3. Ánh sáng mạnh (Tăng độ sáng 40%) - giúp nhận diện dưới ánh đèn/nắng gắt
            bright_face = cv2.convertScaleAbs(aligned_face, alpha=1.4, beta=0)
            features.append(recognizer.feature(bright_face))

            # 4. Tương phản cao - làm rõ các đường nét khuôn mặt
            contrast_face = cv2.convertScaleAbs(
                aligned_face, alpha=1.3, beta=10)
            features.append(recognizer.feature(contrast_face))

            # 5. Ảnh mờ (GaussianBlur) - giúp nhận diện khi camera bị nhòe/di chuyển
            blur_face = cv2.GaussianBlur(aligned_face, (3, 3), 0)
            features.append(recognizer.feature(blur_face))

            # 6. Các biến thể xoay (Xoay đầu nghiêng góc lớn từ -30 đến 30 độ)
            for angle in [-30, -15, 15, 30]:
                M = cv2.getRotationMatrix2D((56, 56), angle, 1.0)
                rotated = cv2.warpAffine(aligned_face, M, (112, 112))
                features.append(recognizer.feature(rotated))

            # 7. Các biến thể dịch chuyển tịnh tiến (Shift/Translation) chống lệch landmarks khi nghiêng đầu
            # Dịch chuyển 5 pixel (~5% ảnh 112x112)
            shift_offsets = [(-5, 0), (5, 0), (0, -5), (0, 5)
                             ]  # trái, phải, lên, xuống
            for dx, dy in shift_offsets:
                M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(aligned_face, M_shift, (112, 112))
                features.append(recognizer.feature(shifted))

            # Lưu vào cache mới
            current_cache[image_path] = {
                "mtime": mtime,
                "name": person_name,
                "features": features
            }
            cache_updated = True
            print(
                f"   Đã trích xuất & tăng cường đặc trưng mới: {filename} (13 biến thể)")

        # Nạp toàn bộ các biến thể đặc trưng vào bộ nhận diện chính
        for feat in current_cache[image_path]["features"]:
            known_face_features.append(feat)
            known_face_names.append(current_cache[image_path]["name"])

# Lưu lại cache nếu có cập nhật mới hoặc có ảnh bị xóa khỏi thư mục dữ liệu
if cache_updated or len(cache) != len(current_cache):
    try:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(current_cache, f)
        print("-> Đã lưu cập nhật bộ nhớ đệm cache mới tích hợp 13 biến thể Augmentation.")
    except Exception as e:
        print(f"-> Lỗi khi lưu file cache: {e}")

print("Nạp dữ liệu hoàn tất.")
print(f"Tổng số mẫu khuôn mặt trong hệ thống: {len(known_face_features)}")

if len(known_face_features) == 0:
    print("Không có dữ liệu khuôn mặt nào trong thư mục 'data/raw_faces'. Vui lòng chạy face_detection.py trước.")
    exit()

# ==============================
# WEBCAM SETUP & OPENCL ACCELERATION
# ==============================
# Khởi động webcam đa luồng
vs = WebcamVideoStream(0).start()
time.sleep(1.0)  # Đợi camera ổn định

# Đọc thử 1 frame để lấy kích thước ban đầu
ret, frame = vs.read()
if not ret or frame is None:
    print("Không thể đọc frame từ webcam. Hãy kiểm tra kết nối camera.")
    vs.release()
    exit()

h_frame, w_frame = frame.shape[:2]

# Cấu hình kích thước ảnh nhỏ cho bộ phát hiện
h_small = int(h_frame * FRAME_RESIZE_SCALE)
w_small = int(w_frame * FRAME_RESIZE_SCALE)

# Khởi tạo YuNet Detector (Kích hoạt tăng tốc GPU OpenCL với kích thước ảnh nhỏ)
try:
    detector = cv2.FaceDetectorYN.create(
        model=MODEL_DET,
        config="",
        input_size=(w_small, h_small),
        score_threshold=0.75,
        nms_threshold=0.3,
        top_k=5000,
        backend_id=cv2.dnn.DNN_BACKEND_DEFAULT,
        # Chạy YuNet trên Radeon GPU thông qua OpenCL
        target_id=cv2.dnn.DNN_TARGET_OPENCL
    )
    print("-> Khởi tạo YuNet phát hiện khuôn mặt trên GPU Radeon (OpenCL).")
except Exception as e:
    print(f"-> Không thể sử dụng OpenCL GPU ({e}). Tự động chạy bằng CPU.")
    detector = cv2.FaceDetectorYN.create(
        model=MODEL_DET,
        config="",
        input_size=(w_small, h_small),
        score_threshold=0.75,
        nms_threshold=0.3,
        top_k=5000
    )

tracker = FaceTracker()
fps_smooth = 30.0

print("\nĐang mở webcam nhận diện khuôn mặt...")
print("Nhấn phím 'q' để thoát chương trình.\n")

# Khởi tạo cửa sổ hiển thị có thể co giãn tự do
# cv2.namedWindow("Face Recognition - SFace GPU & Tracker", cv2.WINDOW_NORMAL)

while True:
    t_start = time.time()
    ret, frame = vs.read()

    if not ret or frame is None:
        print("Không đọc được frame từ webcam")
        break

    # Lật ảnh cho giống gương
    frame = cv2.flip(frame, 1)

    # 1. Downscale khung hình để phát hiện nhanh hơn
    small_frame = cv2.resize(frame, (w_small, h_small))

    # Phát hiện khuôn mặt trên khung hình nhỏ
    retval, faces = detector.detect(small_frame)

    # 2. Phục hồi tọa độ khuôn mặt và điểm mốc (landmarks) về kích thước ảnh gốc
    faces_scaled = []
    if faces is not None:
        for face in faces:
            s_face = face.copy()
            # Nhân ngược tọa độ bounding box (x, y, w, h)
            s_face[0:4] = s_face[0:4] / FRAME_RESIZE_SCALE
            # Nhân ngược tọa độ của 5 điểm mốc (landmarks)
            s_face[4:14] = s_face[4:14] / FRAME_RESIZE_SCALE
            faces_scaled.append(s_face)

    # 3. Chạy thuật toán bám vết khuôn mặt để tránh nhận diện trùng lặp mỗi khung hình
    tracked_faces = tracker.update(
        faces_scaled,
        frame,
        recognizer,
        known_face_features,
        known_face_names,
        COSINE_THRESHOLD
    )

    # 4. Vẽ kết quả lên màn hình
    for tf in tracked_faces:
        x, y, w, h = tf["box"]
        name = tf["name"]
        score = tf["score"]
        face_data = tf["face_data"]

        is_known = name != "Unknown"
        color = (46, 204, 113) if is_known else (
            128, 128, 128)  # Xanh lá / Xám

        # Vẽ bounding box mảnh
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)

        # Vẽ 4 góc bo vuông công nghệ
        corner_len = min(15, int(w * 0.15))
        thickness = 3
        # Góc trên bên trái
        cv2.line(frame, (x, y), (x + corner_len, y), color, thickness)
        cv2.line(frame, (x, y), (x, y + corner_len), color, thickness)
        # Góc trên bên phải
        cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, thickness)
        cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, thickness)
        # Góc dưới bên trái
        cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, thickness)
        cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, thickness)
        # Góc dưới bên phải
        cv2.line(frame, (x + w, y + h),
                 (x + w - corner_len, y + h), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y +
                 h - corner_len), color, thickness)

        # Nhãn nền bán trong suốt dưới mặt
        overlay = frame.copy()
        label_h = 28
        cv2.rectangle(overlay, (x, y + h), (x + w, y + h +
                      label_h), (30, 30, 30), cv2.FILLED)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Text nhãn tên và độ tương đồng Cosine
        label = f"{name} ({score:.2f})" if is_known else f"Unknown ({score:.2f})"
        font_scale = max(0.4, min(0.55, w / 250))
        cv2.putText(
            frame,
            label,
            (x + 5, y + h + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # 5. Tính toán và hiển thị FPS mượt mà
    t_end = time.time()
    dt = t_end - t_start
    if dt > 0:
        fps_curr = 1.0 / dt
        fps_smooth = 0.9 * fps_smooth + 0.1 * fps_curr

    # HUD hiển thị thông số FPS và chế độ tăng tốc
    hud_overlay = frame.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w_frame, 35), (30, 30, 30), cv2.FILLED)
    cv2.addWeighted(hud_overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(
        frame,
        f"NHAN DIEN | FPS: {fps_smooth:.1f} | GPU: Radeon 780M | Multi-thread: ON",
        (15, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 128) if fps_smooth >= 25 else (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.imshow("Face Recognition - SFace GPU & Tracker", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

vs.release()
cv2.destroyAllWindows()
