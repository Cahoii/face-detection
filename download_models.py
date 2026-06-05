import os
import urllib.request
import sys

# Đảm bảo in tiếng Việt trên console Windows không bị lỗi
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

MODELS_DIR = "data/models"
os.makedirs(MODELS_DIR, exist_ok=True)

MODELS = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
}

def download_progress(block_num, block_size, total_size):
    """Hiển thị phần trăm tải xuống đơn giản"""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100, int(downloaded * 100 / total_size))
        # Chỉ in mỗi 10% hoặc khi hoàn thành để tránh tràn log
        if percent % 10 == 0:
            sys.stdout.write(f"\rTiến trình: {percent}% ({downloaded / (1024*1024):.2f} MB / {total_size / (1024*1024):.2f} MB)")
            sys.stdout.flush()

def download_file(url, dest_path):
    print(f"\nĐang tải mô hình từ: {url}")
    print(f"Lưu vào: {dest_path}")
    try:
        # Sử dụng User-Agent để tránh một số server chặn request mặc định của python urllib
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        
        urllib.request.urlretrieve(url, dest_path, reporthook=download_progress)
        print(f"\nTải xuống hoàn tất!")
    except Exception as e:
        print(f"\nLỗi khi tải xuống: {e}")
        # Nếu tải thất bại, xóa file lỗi nếu có
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise e

def ensure_models():
    print("Kiểm tra các mô hình học sâu cần thiết...")
    for name, url in MODELS.items():
        dest_path = os.path.join(MODELS_DIR, name)
        if not os.path.exists(dest_path) or os.path.getsize(dest_path) < 10000:
            download_file(url, dest_path)
        else:
            print(f"Đã tìm thấy mô hình: {dest_path} (Sẵn sàng)")

if __name__ == "__main__":
    ensure_models()
