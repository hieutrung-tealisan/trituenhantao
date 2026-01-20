from ultralytics import YOLO
import numpy as np
import cv2
import os

from utils import read_characters, license_plate_show_strict, \
    validate_plate_strict
from storage import init_db, insert_event, create_alert_if_needed, is_plate_blacklisted

# Nhập đường dẫn cần thiết
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
source_folder = BASE_DIR
input_media = None

# Thư mục lưu kết quả
output_folder = os.path.join(source_folder, 'output_img')
os.makedirs(output_folder, exist_ok=True)

def put_plate_on_image(img, bbox, license_plate_predict):
    x1, y1, x2, y2 = bbox
    # Draw bbox (unchanged)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    lines = license_plate_predict.split("\n")
    plate_h = max(1, y2 - y1)
    plate_w = max(1, x2 - x1)
    img_h, img_w = img.shape[:2]

    # ===== BASE FONT SCALE (by plate + image size) =====
    base_scale = plate_h / 90.0                 # how font relates to plate height
    img_scale = max(img_w, img_h) / 1200.0      # boost for high-res images
    font_scale = base_scale * img_scale
    # clamp to sane bounds
    font_scale = min(max(font_scale, 0.55), 2.4)

    # ===== THICKNESS / OUTLINE =====
    thickness_outline = max(2, int(round(font_scale * 3.2)))
    thickness_inner = max(1, int(round(font_scale * 1.6)))

    # overlay alpha: reduce overlay strength on very large images so it doesn't wash out
    alpha = 0.55 if max(img_w, img_h) < 1600 else 0.45

    # Prefer text above the plate; if not enough room, put below
    margin_top = 8
    y_show = y1 - margin_top
    if y_show < 20:
        y_show = y2 + plate_h + margin_top

    # Precompute sizes for each line and possibly adjust scale to fit width
    line_sizes = []
    effective_scales = []
    max_line_w = 0
    for line in lines:
        # initial measurement with inner thickness (gives expected size)
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness_inner)
        # If line is wider than plate width minus padding, reduce scale
        pad_w = 12  # left+right padding inside overlay
        if tw + pad_w > plate_w:
            scale_factor = (plate_w - pad_w) / max(tw, 1)
            local_scale = font_scale * scale_factor
            # but don't go below small bound
            local_scale = max(local_scale, 0.45)
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, local_scale, max(1, int(round(local_scale * 1.6))))
        else:
            local_scale = font_scale

        line_sizes.append((tw, th))
        effective_scales.append(local_scale)
        if tw > max_line_w:
            max_line_w = tw

    # Overlay box width/height based on widest line
    box_w = max_line_w + 16
    # compute total height for all lines
    line_spacing = 6
    total_h = sum([sz[1] for sz in line_sizes]) + line_spacing * (len(lines) - 1) + 12

    # Ensure overlay fits vertically; if not, try placing below or clamp position
    # If placing above would go out of image top, place below; if below goes out of bottom, clamp to bottom margin
    overlay_top = y_show - total_h if y_show <= y1 else y_show - (line_sizes[0][1])  # compute approximate
    if overlay_top < 4:
        # place below
        y_show = y2 + margin_top
        overlay_top = y_show - total_h + line_sizes[0][1]

    if overlay_top + total_h > img_h - 4:
        # clamp so overlay stays inside image
        overlay_top = max(4, img_h - total_h - 4)
        # recalibrate y_show to start from first line baseline
        y_show = overlay_top + line_sizes[0][1] + 6

    # Draw overlay rectangle (background) using computed width & height, align left to bbox.x1
    box_x1 = x1
    box_x2 = min(img_w - 4, box_x1 + box_w)
    box_y1 = int(overlay_top)
    box_y2 = int(box_y1 + total_h)

    overlay = img.copy()
    cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    # Now draw each line centered horizontally inside the overlay
    cur_y = box_y1 + 6  # start with small top padding
    for idx, line in enumerate(lines):
        tw, th = line_sizes[idx]
        local_scale = effective_scales[idx]
        # compute x so it's centered inside the overlay box
        x_text = box_x1 + (box_w - tw) // 2
        y_text = cur_y + th  # baseline position

        # recalc thicknesses per-line (in case local_scale changed)
        th_inner = max(1, int(round(local_scale * 1.6)))
        th_outline = max(2, int(round(local_scale * 3.2)))

        # draw outline (black, thicker)
        cv2.putText(
            img,
            line,
            (int(x_text), int(y_text)),
            cv2.FONT_HERSHEY_SIMPLEX,
            local_scale,
            (0, 0, 0),
            th_outline,
            cv2.LINE_AA
        )
        # draw inner (visible) text
        cv2.putText(
            img,
            line,
            (int(x_text), int(y_text)),
            cv2.FONT_HERSHEY_SIMPLEX,
            local_scale,
            (255, 255, 0),
            th_inner,
            cv2.LINE_AA
        )

        cur_y += th + line_spacing

    return img

# Hàm chính để xử lý hình ảnh
def process_image(input_media, source_folder, output_folder):
    if input_media is None:
        print("Chưa chọn ảnh đầu vào.")
        return

    init_db()
    media_path = os.path.join(source_folder, input_media) if not os.path.isabs(input_media) else input_media

    # Load Models
    model_detect = YOLO(os.path.join(source_folder, 'models/license_plate_detector_v4.pt'))
    model_rec = YOLO(os.path.join(source_folder, 'models/last.pt'))

    frame = cv2.imread(media_path)
    if frame is None:
        print(f"Không thể đọc hình ảnh: {media_path}")
        return

    # [QUAN TRỌNG] Resize về 640x640 hình ảnh sẽ to rõ trên GUI
    # frame = cv2.resize(frame, (640, 640))

    annotated_frame = frame.copy()
    original_image_filename = f"original_{os.path.basename(input_media)}"
    original_image_path = os.path.join(output_folder, original_image_filename)
    cv2.imwrite(original_image_path, frame)

    results_detect = model_detect(frame, conf=0.3)

    plate_found = False

    for result in results_detect:
        boxes = result.boxes
        for box in boxes:
            r = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = r

            crop_original = frame[y1:y2, x1:x2]
            final_plate = None

            # Vòng lặp thử bộ lọc (Nên giữ để tăng độ chính xác)
            for i, processed_crop in enumerate(generate_processed_crops(crop_original)):
                labels_list, x_list, y_list = read_characters(model_rec, processed_crop)

                if labels_list:
                    raw_plate, is_single_line = license_plate_show_strict(labels_list, x_list, y_list)
                    if not raw_plate:
                        continue

                    final_plate = validate_plate_strict(raw_plate, is_single_line)
                    if not final_plate:
                        continue

                    print(f"-> Tìm thấy (filter {i}): {final_plate}")
                    break

            if final_plate:
                plate_found = True
                annotated_frame = put_plate_on_image(annotated_frame, r, final_plate)

                annotated_image_filename = f"annotated_{os.path.basename(input_media)}"
                annotated_image_path = os.path.join(output_folder, annotated_image_filename)

                # Lưu ảnh bình thường (không cắt cúp)
                cv2.imwrite(annotated_image_path, annotated_frame)

                try:
                    event_id = insert_event(
                        final_plate,
                        source="photo",
                        image_path=annotated_image_path,
                        bbox=[int(v) for v in r.tolist()],
                        meta={"original_image_path": original_image_path}
                    )

                    if is_plate_blacklisted(final_plate):
                        create_alert_if_needed(event_id, final_plate, source="photo", message="Blacklist hit")

                    print(f"Đã lưu biển số: {final_plate}")
                except Exception as exc:
                    print(f"Lỗi DB: {exc}")

    if not plate_found:
        print("Không nhận diện được biển số nào trong ảnh.")
    else:
        print(f"Xử lý hoàn tất.")



def generate_processed_crops(image_crop):
    # 1. Ảnh gốc
    yield image_crop

    # 2. Ảnh xám + Tăng tương phản (Cân bằng sáng)
    gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    yield cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2BGR)  # Chuyển lại BGR để model Model đọc

    # 3. Phóng to 2x (Giúp đọc biển số nhỏ/mờ)
    h, w = image_crop.shape[:2]
    upscaled = cv2.resize(image_crop, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    yield upscaled

    # 4. Làm sắc nét (Sharpen)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(image_crop, -1, kernel)
    yield sharpened

if __name__ == "__main__":
    process_image(input_media, source_folder, output_folder)

