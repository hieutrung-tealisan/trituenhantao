import cv2
import pandas as pd
import numpy as np


# Giữ nguyên hàm vẽ khung
def draw_border(img, top_left, bottom_right, color=(0, 255, 0), thickness=2, line_length=20):
    x1, y1 = top_left
    x2, y2 = bottom_right
    cv2.line(img, (x1, y1), (x1 + line_length, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + line_length), color, thickness)
    cv2.line(img, (x2, y1), (x2 - line_length, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + line_length), color, thickness)
    cv2.line(img, (x1, y2), (x1 + line_length, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - line_length), color, thickness)
    cv2.line(img, (x2, y2), (x2 - line_length, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - line_length), color, thickness)
    return img


# Giữ nguyên hàm overlay
def apply_overlay(frame, x1_lp, y1_lp, x2_lp, y2_lp, color=(0, 0, 255), alpha=0.4):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1_lp, y1_lp), (x2_lp, y2_lp), color, -1)  # Màu đỏ
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame


# Giữ nguyên hàm vẽ text
def put_license_plate_text(frame, plate_text, x1_lp, y1_lp):
    lines = plate_text.split('\n')
    font_scale = 1.5
    thickness = 5
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Kiểm tra list lines có rỗng không để tránh lỗi
    if not lines:
        return frame

    (text_width, text_height), baseline = cv2.getTextSize(lines[0], font, font_scale, thickness)
    line_height = text_height + baseline
    max_text_width = max([cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines])
    total_text_height = len(lines) * line_height
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (x1_lp, y1_lp - total_text_height - 10),
                  (x1_lp + max_text_width, y1_lp + 10),
                  (0, 0, 0),
                  -1)
    alpha = 0.5
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    # Vẽ văn bản lên hình ảnh
    for i, line in enumerate(lines):
        y_position = y1_lp - 10 - (len(lines) - i - 1) * line_height
        cv2.putText(frame, line, (x1_lp, y_position), font, font_scale, (255, 255, 0), thickness)

    return frame


def process_frame(frame, df_results, frame_nmr):
    # Lọc dữ liệu từ DataFrame
    df_ = df_results[df_results['frame_nmr'] == frame_nmr]
    for idx, row in df_.iterrows():
        # Dữ liệu từ add_missing_data đã là string dạng "x1,y1,x2,y2"
        car_bbox = list(map(float, row['car_bbox'].split(',')))
        x1, y1, x2, y2 = map(int, car_bbox)

        lp_bbox = list(map(float, row['license_plate_bbox'].split(',')))
        x1_lp, y1_lp, x2_lp, y2_lp = map(int, lp_bbox)

        frame = apply_overlay(frame, x1_lp, y1_lp, x2_lp, y2_lp)
        draw_border(frame, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)
        cv2.rectangle(frame, (x1_lp, y1_lp), (x2_lp, y2_lp), (0, 0, 255), 2)
        plate_text = row['license_plate_text']
        frame = put_license_plate_text(frame, plate_text, x1_lp, y1_lp)
    return frame


def process_video(input_video_path, output_video_path, df_results):
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    frame_nmr = -1
    ret = True
    while ret:
        ret, frame = cap.read()
        frame_nmr += 1
        if ret:
            frame = process_frame(frame, df_results, frame_nmr)
            out.write(frame)
        else:
            break
    out.release()
    cap.release()


def main(input_video_path, output_video_path, results_data):
    # Chuyển list of dicts thành DataFrame để dễ xử lý trong process_frame
    df_results = pd.DataFrame(results_data)
    process_video(input_video_path, output_video_path, df_results)