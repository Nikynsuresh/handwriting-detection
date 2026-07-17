import cv2
import numpy as np
import torch

def preprocess_image(image_path_or_bytes):
    if isinstance(image_path_or_bytes, str):
        img = cv2.imread(image_path_or_bytes)
    else:
        nparr = np.frombuffer(image_path_or_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Image could not be read')
    (max_h, max_w) = (1200, 1600)
    (h, w) = img.shape[:2]
    if h > max_h or w > max_w:
        scale = min(max_h / h, max_w / w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    (_, thresh) = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.mean(border_pixels) < 50:
        thresh = cv2.bitwise_not(thresh)
    return (img, thresh)

def merge_overlapping_boxes(boxes, max_y_dist_ratio=0.8):
    if len(boxes) == 0:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged_boxes = []
    while len(boxes) > 0:
        curr = boxes.pop(0)
        (cx1, cy1, cw, ch) = curr
        (cx2, cy2) = (cx1 + cw, cy1 + ch)
        merged_any = False
        for (i, other) in enumerate(boxes):
            (ox1, oy1, ow, oh) = other
            (ox2, oy2) = (ox1 + ow, oy1 + oh)
            ix1 = max(cx1, ox1)
            ix2 = min(cx2, ox2)
            horizontal_overlap = ix2 - ix1
            min_w = min(cw, ow)
            if horizontal_overlap > 0.2 * min_w:
                y_gap = max(0, oy1 - cy2) if oy1 > cy2 else max(0, cy1 - oy2)
                avg_h = (ch + oh) / 2.0
                if y_gap < max_y_dist_ratio * avg_h:
                    cx1 = min(cx1, ox1)
                    cy1 = min(cy1, oy1)
                    cx2 = max(cx2, ox2)
                    cy2 = max(cy2, oy2)
                    cw = cx2 - cx1
                    ch = cy2 - cy1
                    curr = [cx1, cy1, cw, ch]
                    boxes.pop(i)
                    merged_any = True
                    break
        if merged_any:
            boxes.insert(0, curr)
        else:
            merged_boxes.append(curr)
    merged_boxes = sorted(merged_boxes, key=lambda b: b[0])
    return merged_boxes

def segment_characters(thresh_img, min_area=15, min_height=6, min_width=3):
    (contours, _) = cv2.findContours(thresh_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area >= min_area and h >= min_height and (w >= min_width):
            if w / h < 8.0 and h / w < 8.0:
                boxes.append([x, y, w, h])
    boxes = merge_overlapping_boxes(boxes)
    return boxes

def extract_and_preprocess_character(thresh_img, box, target_size=28, padding_ratio=0.15):
    (x, y, w, h) = box
    crop = thresh_img[y:y + h, x:x + w]
    max_dim = max(h, w)
    square_crop = np.zeros((max_dim, max_dim), dtype=np.uint8)
    y_offset = (max_dim - h) // 2
    x_offset = (max_dim - w) // 2
    square_crop[y_offset:y_offset + h, x_offset:x_offset + w] = crop
    pad_val = int(max_dim * padding_ratio)
    pad_val = max(2, pad_val)
    padded_crop = cv2.copyMakeBorder(square_crop, pad_val, pad_val, pad_val, pad_val, cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(padded_crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized

def prepare_for_cnn(char_img):
    transposed = char_img.T
    mean = 0.1736
    std = 0.3317
    normalized = (transposed - mean) / std
    tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor

def get_character_sequence(img_path_or_bytes):
    (color_img, thresh_img) = preprocess_image(img_path_or_bytes)
    boxes = segment_characters(thresh_img)
    if not boxes:
        return (color_img, thresh_img, [])
    avg_width = np.mean([b[2] for b in boxes])
    space_threshold = avg_width * 0.8
    characters = []
    for i in range(len(boxes)):
        box = boxes[i]
        char_img = extract_and_preprocess_character(thresh_img, box)
        cnn_tensor = prepare_for_cnn(char_img)
        is_space_after = False
        if i < len(boxes) - 1:
            next_box = boxes[i + 1]
            gap = next_box[0] - (box[0] + box[2])
            if gap > space_threshold:
                is_space_after = True
        characters.append({'box': box, 'crop': char_img, 'tensor': cnn_tensor, 'is_space_after': is_space_after})
    return (color_img, thresh_img, characters)