# utils.py
import numpy as np
import cv2
import csv
import easyocr

# Function to map numbers to letters for specific positions
def number_to_letter(num):
    mapping = {
        '0': 'A',
        '1': 'B',
        '2': 'C',
        '3': 'D',
        '4': 'E',
        '5': 'F',
        '6': 'G',
        '7': 'H',
        '8': 'K',
        '9': 'L'
    }
    return mapping.get(num, num)

def letter_to_number(letter):
    mapping = {
        'A': '4',
        'B': '8',
        'E': '3',
        'G': '6',
        'I': '1',
        'O': '0',
        'Q': '0',
        'S': '5',
        'Z': '2'
    }
    return mapping.get(letter, letter)


def license_plate_show_strict(labels, x_list, y_list):
    characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    chars = []

    for i in range(len(labels)):
        idx = int(labels[i])
        if 0 <= idx < len(characters):
            chars.append({
                "char": characters[idx],
                "x": x_list[i],
                "y": y_list[i]
            })

    if len(chars) < 8:
        return None, None  # Quá ít → loại

    # Sort theo Y
    chars_y = sorted(chars, key=lambda c: c["y"])

    # Tìm gap Y lớn nhất
    max_gap = 0
    split_idx = -1
    for i in range(len(chars_y) - 1):
        gap = chars_y[i + 1]["y"] - chars_y[i]["y"]
        if gap > max_gap:
            max_gap = gap
            split_idx = i

    # Threshold chia dòng (tùy model, thường 8–12)
    if max_gap > 10:
        top = chars_y[:split_idx + 1]
        bottom = chars_y[split_idx + 1:]

        top = sorted(top, key=lambda c: c["x"])
        bottom = sorted(bottom, key=lambda c: c["x"])

        plate_raw = "".join(c["char"] for c in top + bottom)
        return plate_raw, False  # 2 dòng
    else:
        chars_x = sorted(chars, key=lambda c: c["x"])
        plate_raw = "".join(c["char"] for c in chars_x)
        return plate_raw, True   # 1 dòng


def validate_plate_strict(plate, is_single_line):
    if not plate:
        return None

    plate = "".join(c for c in plate if c.isalnum()).upper()

    if len(plate) not in (8, 9):
        return None

    p = list(plate)

    # 0–1: Mã tỉnh → SỐ
    if not (p[0].isdigit() and p[1].isdigit()):
        return None

    # 2: Series → CHỮ
    if not p[2].isalpha():
        return None

    # 3: Có thể số hoặc chữ → OK

    # 4 trở đi → CHỈ ĐƯỢC LÀ SỐ
    for i in range(4, len(p)):
        if not p[i].isdigit():
            return None

    # Format hiển thị
    if is_single_line:
        if len(p) == 8:
            return f"{plate[:3]}-{plate[3:]}"
        else:
            return f"{plate[:3]}-{plate[3:6]}.{plate[6:]}"
    else:
        if len(p) == 8:
            return f"{plate[:2]}-{plate[2:4]}\n{plate[4:]}"
        else:
            return f"{plate[:2]}-{plate[2:4]}\n{plate[4:7]}.{plate[7:]}"

def read_characters(model_rec, crop):
    # Recognize characters in the cropped plate
    results_rec = model_rec(crop, conf=0.4)

    # Process recognition results
    labels_list = []
    x_list = []
    y_list = []

    for rec_result in results_rec:
        rec_boxes = rec_result.boxes
        for rec_box in rec_boxes:
            cls = int(rec_box.cls.cpu().numpy().item())
            x_center = rec_box.xywh[0][0].cpu().numpy().item()
            y_center = rec_box.xywh[0][1].cpu().numpy().item()
            labels_list.append(cls)
            x_list.append(x_center)
            y_list.append(y_center)

    return labels_list, x_list, y_list

def get_car(license_plate_bbox, vehicle_track_ids):
    x1, y1, x2, y2 = license_plate_bbox

    for vehicle in vehicle_track_ids:
        xcar1, ycar1, xcar2, ycar2, car_id = vehicle
        if x1 >= xcar1 and y1 >= ycar1 and x2 <= xcar2 and y2 <= ycar2:
            return vehicle  # Trả về phương tiện chứa biển số
    return None

