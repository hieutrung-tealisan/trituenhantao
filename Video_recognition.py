from ultralytics import YOLO
import cv2
import numpy as np
from sort.sort import Sort
from utils import (
    get_car,
    read_characters,
    license_plate_show_strict,
    validate_plate_strict
)
from add_missing_data import interpolate_bounding_boxes
from storage import (
    init_db,
    insert_event,
    create_alert_if_needed,
    is_plate_blacklisted,
    is_plate_whitelisted,
    normalize_plate,
)
def load_models():
    vehicle_model = YOLO('yolov8n.pt')  # Path to your vehicle detection model
    license_plate_detector = YOLO('./models/license_plate_detector_v4.pt')  # Path to your license plate detection model
    character_recognition_model = YOLO('./models/last.pt')  # Path to your character recognition model
    return vehicle_model, license_plate_detector, character_recognition_model


def process_frame(
    frame,
    vehicle_model,
    license_plate_detector,
    character_recognition_model,
    mot_tracker,
    vehicles,
    results,
    frame_nmr,
    alert_state,
    alert_gap_frames
):
    """
    Xử lý từng frame:
    - Detect xe
    - Track xe
    - Detect biển số
    - OCR ký tự
    - Ghép + validate STRICT
    - LƯU CHỈ BIỂN HỢP LỆ vào results (để voting sau)
    """

    # 1. Detect phương tiện
    detections = vehicle_model(frame)[0]
    detections_ = []
    for det in detections.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = det
        if int(class_id) in vehicles:
            detections_.append([x1, y1, x2, y2, score])

    # 2. Tracker
    track_ids = mot_tracker.update(np.asarray(detections_))

    # 3. Detect biển số
    lp_results = license_plate_detector(frame)[0]
    license_plate_list = []
    for lp in lp_results.boxes.data.tolist():
        x1, y1, x2, y2, score, _ = lp
        license_plate_list.append([x1, y1, x2, y2, score])

    # 4. Gán biển số cho xe + OCR
    for lp in license_plate_list:
        x1, y1, x2, y2, score = lp
        license_plate_bbox = [x1, y1, x2, y2]

        vehicle = get_car(license_plate_bbox, track_ids)
        if vehicle is None:
            continue

        xcar1, ycar1, xcar2, ycar2, car_id = vehicle

        # Cắt ảnh biển số
        license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2)]
        if license_plate_crop.size == 0:
            continue

        # OCR ký tự
        labels_list, x_list, y_list = read_characters(
            character_recognition_model,
            license_plate_crop
        )

        if not labels_list:
            continue

        # ===== STRICT PIPELINE =====

        raw_plate, is_single_line = license_plate_show_strict(
            labels_list, x_list, y_list
        )

        if not raw_plate:
            continue

        final_plate = validate_plate_strict(
            raw_plate, is_single_line
        )

        if not final_plate:
            continue

        print(
            f"[FRAME {frame_nmr}] Car {car_id} | Plate: {final_plate}"
        )

        # ===== LƯU CHỈ BIỂN HỢP LỆ =====
        if car_id not in results[frame_nmr]:
            results[frame_nmr][car_id] = {
                'car_bbox': [xcar1, ycar1, xcar2, ycar2],
                'license_plate_bbox': [x1, y1, x2, y2],
                'license_plate_text': final_plate
            }

def process_video(video_path, vehicle_model, license_plate_detector, character_recognition_model, mot_tracker, vehicles):
    results = {}
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    alert_gap_frames = int(fps * 2) if fps and fps > 0 else 30
    alert_state = {}
    frame_nmr = -1
    ret = True
    while ret:
        frame_nmr += 1
        ret, frame = cap.read()
        if ret:
            results[frame_nmr] = {}
            # process_frame vẫn giữ nguyên logic cũ, nó sẽ insert vào DB khi detect được
            process_frame(frame, vehicle_model, license_plate_detector, character_recognition_model, mot_tracker,
                          vehicles, results, frame_nmr, alert_state, alert_gap_frames)
    cap.release()
    return results


def convert_results_to_list(results):
    """Chuyển đổi format nested dict sang list of dicts (giống cấu trúc đọc từ CSV cũ)"""
    data_list = []
    for frame_nmr in results:
        for car_id in results[frame_nmr]:
            data = results[frame_nmr][car_id]
            # Format lại chuỗi bbox thành string để giống logic cũ hoặc giữ list tùy ý.
            # Ở đây ta giữ list để dễ xử lý sau này, nhưng add_missing_data đang expect string 'x,y,x,y'
            # Nên ta convert sang string
            car_bbox_str = ','.join(map(str, data['car_bbox']))
            lp_bbox_str = ','.join(map(str, data['license_plate_bbox']))

            row = {
                'frame_nmr': str(frame_nmr),
                'car_id': str(car_id),
                'car_bbox': f"[{car_bbox_str}]",  # Format giả lập giống cách lưu csv cũ để regex chạy đúng
                'license_plate_bbox': f"[{lp_bbox_str}]",
                'license_plate_text': data['license_plate_text']
            }
            data_list.append(row)
    return data_list


def save_unique_events_to_db(interpolated_data):
    """
    Hàm này nhận dữ liệu đã được 'bầu chọn' (voting) và làm mượt.
    Mỗi car_id bây giờ đã có biển số chuẩn nhất (most_common_text).
    Ta chỉ lưu 1 bản ghi duy nhất cho mỗi car_id vào DB.
    """
    saved_car_ids = set()  # Tập hợp lưu các ID xe đã xử lý

    # Duyệt qua dữ liệu đã xử lý
    for row in interpolated_data:
        car_id = row['car_id']
        plate_text = row['license_plate_text']
        frame_nmr = row['frame_nmr']

        # Parse lại bbox từ string (do add_missing_data trả về string)
        # format string: "100,200,300,400"
        try:
            lp_bbox = list(map(float, row['license_plate_bbox'].split(',')))
            car_bbox = list(map(float, row['car_bbox'].split(',')))
        except:
            lp_bbox = []
            car_bbox = []

        # Nếu xe này chưa được lưu vào DB
        if car_id not in saved_car_ids:
            try:
                # 1. Lưu vào SQLite
                event_id = insert_event(
                    plate_text,
                    source="video",
                    image_path=None,
                    bbox=[int(v) for v in lp_bbox] if lp_bbox else None,
                    meta={
                        "frame": int(frame_nmr),
                        "car_id": int(float(car_id)),
                        "car_bbox": [int(v) for v in car_bbox] if car_bbox else None,
                        "note": "Best voted result form video"  # Ghi chú đây là kết quả tốt nhất
                    },
                )

                # 2. Xử lý Cảnh báo (Whitelist/Blacklist)
                # Vì đây là kết quả chuẩn nhất, nên việc cảnh báo sẽ chính xác hơn
                if is_plate_blacklisted(plate_text):
                    create_alert_if_needed(event_id, plate_text, source="video",
                                           message="Phát hiện xe Blacklist trong video")

                print(f"--> Đã lưu DB (Final): Car {car_id} - Biển: {plate_text}")

                # Đánh dấu đã lưu xe này
                saved_car_ids.add(car_id)

            except Exception as e:
                print(f"Lỗi lưu DB cho xe {car_id}: {e}")


def main(video_path):
    # 1. Load models
    vehicle_model, license_plate_detector, character_recognition_model = load_models()
    init_db()

    # 2. Initialize tracker
    mot_tracker = Sort(max_age=25, min_hits=3, iou_threshold=0.3)
    vehicles = [2, 3, 5, 7]

    # 3. Process video (Chỉ lấy dữ liệu thô, KHÔNG lưu DB ở đây nữa)
    print("Đang xử lý video raw...")
    results_dict = process_video(video_path, vehicle_model, license_plate_detector, character_recognition_model,
                                 mot_tracker,
                                 vehicles)

    # 4. Chuyển đổi format để chuẩn bị làm sạch
    raw_data_list = []
    for frame_nmr in results_dict:
        for car_id in results_dict[frame_nmr]:
            data = results_dict[frame_nmr][car_id]
            car_bbox_str = ','.join(map(str, data['car_bbox']))
            lp_bbox_str = ','.join(map(str, data['license_plate_bbox']))
            raw_data_list.append({
                'frame_nmr': str(frame_nmr),
                'car_id': str(car_id),
                'car_bbox': car_bbox_str,
                'license_plate_bbox': lp_bbox_str,
                'license_plate_text': data['license_plate_text']
            })

    # 5. [QUAN TRỌNG] : Bầu chọn và nội suy dữ liệu (Voting & Interpolation)
    # Hàm interpolate_bounding_boxes trong add_missing_data.py đã có sẵn logic:
    # most_common_text = unique_texts[np.argmax(counts)] -> Chọn biển xuất hiện nhiều nhất
    print("Đang xử lý hậu kỳ (Voting biển số & Interpolation)...")
    interpolated_data = interpolate_bounding_boxes(raw_data_list)

    # 6. [MỚI] : Lưu kết quả chuẩn duy nhất vào DB
    print("Đang lưu kết quả chuẩn vào SQLite...")
    save_unique_events_to_db(interpolated_data)

    # 7. Trả về dữ liệu đã làm sạch cho GUI hiển thị/vẽ video
    return interpolated_data