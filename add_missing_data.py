# add_missing_data.py
import csv
import numpy as np
from scipy.interpolate import interp1d


def interpolate_bounding_boxes(data):
    # data là list of dictionaries
    if not data:
        return []

    frame_numbers = np.array([int(row['frame_nmr']) for row in data])
    car_ids = np.array([int(float(row['car_id'])) for row in data])

    # Xử lý chuỗi bbox (vd: '[100, 200, 300, 400]') thành list float
    # Chúng ta loại bỏ ngoặc vuông và split
    car_bboxes = np.array(
        [list(map(float, row['car_bbox'].replace('[', '').replace(']', '').split(','))) for row in data])
    license_plate_bboxes = np.array(
        [list(map(float, row['license_plate_bbox'].replace('[', '').replace(']', '').split(','))) for row in data])

    license_plate_texts = np.array([row['license_plate_text'] for row in data])
    interpolated_data = []
    unique_car_ids = np.unique(car_ids)

    for car_id in unique_car_ids:
        car_mask = car_ids == car_id
        car_frame_numbers = frame_numbers[car_mask]
        car_bboxes_data = car_bboxes[car_mask]
        license_plate_bboxes_data = license_plate_bboxes[car_mask]
        license_plate_texts_data = license_plate_texts[car_mask]

        full_frame_numbers = np.arange(car_frame_numbers.min(), car_frame_numbers.max() + 1)
        car_bboxes_interpolated = []
        license_plate_bboxes_interpolated = []

        if len(car_frame_numbers) == 1:
            car_bboxes_interpolated = np.tile(car_bboxes_data[0], (len(full_frame_numbers), 1))
            license_plate_bboxes_interpolated = np.tile(license_plate_bboxes_data[0], (len(full_frame_numbers), 1))
        else:
            for i in range(4):
                interp_func = interp1d(car_frame_numbers, car_bboxes_data[:, i], kind='linear',
                                       fill_value='extrapolate')
                car_bboxes_interpolated.append(interp_func(full_frame_numbers))
                interp_func_lp = interp1d(car_frame_numbers, license_plate_bboxes_data[:, i], kind='linear',
                                          fill_value='extrapolate')
                license_plate_bboxes_interpolated.append(interp_func_lp(full_frame_numbers))

            car_bboxes_interpolated = np.stack(car_bboxes_interpolated, axis=1)
            license_plate_bboxes_interpolated = np.stack(license_plate_bboxes_interpolated, axis=1)

        unique_texts, counts = np.unique(license_plate_texts_data, return_counts=True)
        most_common_text = unique_texts[np.argmax(counts)]
        license_plate_texts_interpolated = [most_common_text] * len(full_frame_numbers)

        for idx, frame_number in enumerate(full_frame_numbers):
            row = {
                'frame_nmr': int(frame_number),
                'car_id': str(car_id),
                # Lưu bbox dưới dạng string đơn giản để visualize dễ đọc
                'car_bbox': ','.join(map(str, car_bboxes_interpolated[idx])),
                'license_plate_bbox': ','.join(map(str, license_plate_bboxes_interpolated[idx])),
                'license_plate_text': license_plate_texts_interpolated[idx]
            }
            interpolated_data.append(row)

    return interpolated_data


def main(data):
    # Hàm main bây giờ chỉ đóng vai trò wrapper
    interpolated_data = interpolate_bounding_boxes(data)
    return interpolated_data
