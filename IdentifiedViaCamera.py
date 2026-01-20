import cv2
import os
from collections import Counter
from time import time
import torch
from ultralytics import YOLO
from utils import (
    license_plate_show_strict,
    validate_plate_strict,
)

from storage import (
    init_db,
    insert_event,
    create_alert_if_needed,
    is_plate_blacklisted,
    is_plate_whitelisted,
    normalize_plate,
)

# Đường dẫn lưu kết quả
output_folder = 'output_camera'
os.makedirs(output_folder, exist_ok=True)
# Hàm kiểm tra biển số đã tồn tại trong CSV hay chưa

def put_plate_on_image(img, bbox, license_plate_predict):
    x1, y1, x2, y2 = bbox

    # Vẽ khung biển số (màu đỏ)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Chia biển số thành các dòng (nếu có ký tự xuống dòng)
    lines = license_plate_predict.split("\n")

    # Cấu hình font chữ và độ dày
    font_scale = 1.2
    font_thickness = 2
    text_color = (255, 255, 0)  # Màu xanh lá

    # Tính chiều cao dòng text
    text_height = 0
    for line in lines:
        text_size, _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        text_height = max(text_height, text_size[1])

    # Xác định vị trí hiển thị text (dưới hoặc trên biển số)
    y_text_start = y1 - len(lines) * (text_height + 10) if y1 > len(lines) * (text_height + 10) else y2 + 20

    for idx, line in enumerate(lines):
        # Tính vị trí từng dòng text
        y_text = y_text_start + idx * (text_height + 10)
        text_size, _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        # Vẽ nền màu đen mờ phía sau văn bản
        text_width = text_size[0]
        text_height = text_size[1]
        padding = 10  # Khoảng cách giữa văn bản và nền
        background_y1 = y_text - text_height - padding
        background_y2 = y_text + padding

        # Vẽ nền màu đen mờ
        overlay = img.copy()  # Tạo bản sao của ảnh để overlay
        cv2.rectangle(
            overlay,
            (x1 - padding, background_y1),
            (x1 + text_width + padding, background_y2),
            (0, 0, 0),  # Màu nền (đen)
            -1  # Độ dày âm để tô đầy hình chữ nhật
        )
        alpha = 0.5  # Độ trong suốt của nền
        img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

        # Hiển thị từng dòng text lên ảnh
        cv2.putText(
            img,
            line,
            (x1, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA
        )

    return img

# Hàm khởi tạo mô hình YOLO
def init_models(model_detect_path='./models/license_plate_detector_v4.pt', model_rec_path='./models/last.pt'):
    # Sử dụng GPU nếu có, nếu không dùng CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")  # In ra thiết bị đang sử dụng

    model_detect = YOLO(model_detect_path).to(device)
    model_rec = YOLO(model_rec_path).to(device)
    return model_detect, model_rec

# Hàm nhận diện biển số qua camera
def recognize_license_plate_from_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không thể mở camera.")
        return

    model_detect, model_rec = init_models()
    init_db()

    plate_counts = []
    start_time = time()
    plate_time_threshold = 2

    plate_states = {}
    presence_gap_seconds = 5

    print("Đang chạy nhận diện... Nhấn 'q' để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không thể đọc khung hình từ camera.")
            break

        now = time()

        # Dọn trạng thái cũ
        for plate_key, state in list(plate_states.items()):
            if now - state["last_seen"] > presence_gap_seconds:
                del plate_states[plate_key]

        blacklist_hit = False
        whitelist_hit = False

        # 1. Detect biển số
        results_detect = model_detect(frame, conf=0.4, verbose=False)

        for result in results_detect:
            for box in result.boxes:
                r = box.xyxy[0].cpu().numpy().astype(int)
                crop = frame[r[1]:r[3], r[0]:r[2]]

                # 2. Recognize ký tự
                results_rec = model_rec(crop, conf=0.4, verbose=False)

                labels_list, x_list, y_list = [], [], []
                for rec_result in results_rec:
                    for rec_box in rec_result.boxes:
                        cls = int(rec_box.cls.cpu().numpy().item())
                        x_center = rec_box.xywh[0][0].cpu().numpy().item()
                        y_center = rec_box.xywh[0][1].cpu().numpy().item()
                        labels_list.append(cls)
                        x_list.append(x_center)
                        y_list.append(y_center)

                if not labels_list:
                    continue

                # 3. GHÉP + VALIDATE (STRICT)
                raw_plate, is_single_line = license_plate_show_strict(
                    labels_list, x_list, y_list
                )
                if not raw_plate:
                    continue

                final_plate = validate_plate_strict(raw_plate, is_single_line)
                if not final_plate:
                    continue

                # Chuẩn hóa key
                plate_key = normalize_plate(final_plate)
                list_type = None

                # 4. Kiểm tra blacklist / whitelist
                try:
                    if is_plate_blacklisted(final_plate):
                        list_type = "blacklist"
                        blacklist_hit = True
                    elif is_plate_whitelisted(final_plate):
                        list_type = "whitelist"
                        whitelist_hit = True
                except Exception as exc:
                    print(f"Lỗi kiểm tra danh sách: {exc}")

                # 5. Quản lý trạng thái alert
                state = plate_states.get(plate_key)
                if list_type:
                    if state is None or state.get("list_type") != list_type:
                        state = {
                            "last_seen": now,
                            "list_type": list_type,
                            "alert_sent": False,
                        }
                        plate_states[plate_key] = state
                    else:
                        state["last_seen"] = now
                elif plate_key in plate_states:
                    del plate_states[plate_key]

                # 6. Voting (CHỈ BIỂN HỢP LỆ)
                plate_counts.append(final_plate)

                if now - start_time >= plate_time_threshold:
                    count_occurrences = sum(1 for p in plate_counts if p == final_plate)

                    if count_occurrences > 5:
                        frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                        should_alert = (
                            list_type is not None
                            and state is not None
                            and not state.get("alert_sent", False)
                        )

                        try:
                            event_id = insert_event(
                                final_plate,
                                source="camera",
                                image_path=None,
                                bbox=[int(v) for v in r.tolist()],
                                meta={
                                    "frame": frame_index,
                                    "camera_index": 0,
                                },
                            )
                            print(f"Log DB: {final_plate} (List: {list_type})")

                            if should_alert:
                                create_alert_if_needed(
                                    event_id,
                                    final_plate,
                                    source="camera",
                                    cooldown_seconds=0,
                                )
                                state["alert_sent"] = True
                                print(f"!!! CẢNH BÁO: {final_plate} ({list_type}) !!!")

                        except Exception as exc:
                            print(f"Lỗi lưu DB: {exc}")

                    plate_counts = []
                    start_time = now

                # 7. Vẽ biển số
                frame = put_plate_on_image(frame, r, final_plate)

        # 8. Hiển thị cảnh báo
        height, width = frame.shape[:2]

        if blacklist_hit and int(now * 4) % 2 == 0:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 10)
            cv2.putText(frame, "CANH BAO: XE BLACKLIST", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        elif whitelist_hit:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 255, 0), 10)
            cv2.putText(frame, "XE WHITELIST", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        cv2.putText(frame, "Nhan 'q' de thoat", (10, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Camera - Nhan dien bien so xe", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
