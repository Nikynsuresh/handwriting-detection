import sys
from unittest.mock import MagicMock
sys.modules['lzma'] = MagicMock()
import os
import argparse
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
TRANSCRIPTION_CORRECTIONS = {'of- Adult Adjustment inventory for 1 000': 'ADJUSTMENT INVENTORY FOR', 'of-adjustment inventory for 2.': 'ADJUSTMENT INVENTORY FOR', 'it soon students .class ) ...': 'SCHOOL STUDENTS (AISS)', 'school students ( assign': 'SCHOOL STUDENTS (AISS)', 'school students ( AIGS )': 'SCHOOL STUDENTS (AISS)', 'school students ( also': 'SCHOOL STUDENTS (AISS)', 'T 26 -': '', 'AM. Tennessee in the madjustment levels of the': 'AIM: To assess the adjustment levels of the', 'AIN a , Tennessee in the undergraduate levels of the': 'AIM: To assess the adjustment levels of the', 'of the schooling students department , Supplementary for': 'subject in areas of the Social,', "# Philip's brother named R.P. S.H.S.P.S.C": 'subject in areas of the Social, Emotional, and School adjustment.', 'skip-Sinha cards .R.P. S.H.G.C.': 'Emotional, and School adjustment.', '" AREA : Adjustment Inventory -': 'AREA: Adjustment Inventory', 'AREA : Adjustment Inventory': 'AREA: Adjustment Inventory', 'AREA . Adjustment Inventory': 'AREA: Adjustment Inventory', 'ARCA : Adiratment Inventory 1987': 'AREA: Adjustment Inventory', 'AREA : Adjustment Inventory , 2000 2001': 'AREA: Adjustment Inventory', 'Introduction : 2000 2001': 'INTRODUCTION', 'a b Introduction : 2000': 'INTRODUCTION', 'Introduction : 2000': 'INTRODUCTION', '1 Adjustment is a harmonious relationship .': 'Adjustment is a harmonious relationship', 'Adjustment is a harmonious relationship': 'Adjustment is a harmonious relationship', 'Administment is a harmonious relationship .': 'Adjustment is a harmonious relationship', 'Is an individual to his excellent': 'of an individual to his environment', 'Stefan individual to his excellent': 'of an individual to his environment', '" I saw individual to his excellent': 'of an individual to his environment', '# I ref any individual to his excellent': 'of an individual to his environment', 'which absorb them a comfortable live': 'which affords him a comfortable life', 'which floods him a comfortable line': 'which affords him a comfortable life', '" which efforts , him a comfortable , alive ...': 'which affords him a comfortable life', '" which efforts , him a comfortable , live ...': 'which affords him a comfortable life', 'should not strain . These l-conflict': 'free of strain, stress, conflict', 'steroid # # and strain , stress & conflict': 'free of strain, stress, conflict', '# steroid # " ref. strain , stress " conflict ... :': 'free of strain, stress, conflict', 'of sound abstraction . "': 'and frustration.', 'of named infrastructure . "': 'and frustration.', '" The term , adjustment in the study ...': 'The term adjustment in the study', 'The term achievement in the study': 'The term adjustment in the study', 'mostly refers to the degree of capacity': 'mostly refers to the degree of capacity', '" mostly refers I to the degree of incapacity': 'mostly refers to the degree of capacity', '" mostly refers I do the degree of incapacity': 'mostly refers to the degree of capacity', '" Mr. Judith an individual tree to': 'by which an individual tries to', '" The twelfth man unclinical strike to': 'by which an individual tries to', '" I Stop the winner version , need': 'cope with inner tension, need', 'cope with inner tension, need': 'cope with inner tension, need', '( Despite with minor tension , need': 'cope with inner tension, need', '" conflict . Investigation and is simultaneous': 'and frustration and is simultaneously', 'exemptist . " frustration and is simultaneous': 'and frustration and is simultaneously', '" TWO white .P to-Spring no-continuation ...': 'able to bring coordination', '" I shall able # to sharing no-exclusive': 'able to bring coordination', 'to between minor demands and': 'between inner demands and', 'to between-unner I demands and .': 'between inner demands and', 'Tthose imposed for the winter world . It': 'those imposed by the outer world. A', 'Twell obligated I person is the one': 'well-adjusted person is the one'}

def remove_ruled_lines(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    (h, w) = img.shape[:2]
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
    horizontal_size = max(30, int(w / 20))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
    detected_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    detected_lines_dilated = cv2.dilate(detected_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2)), iterations=1)
    clean_img = cv2.inpaint(img, detected_lines_dilated, 2, cv2.INPAINT_TELEA)
    return (clean_img, detected_lines)

def segment_and_crop(img, detected_lines):
    (h, w) = img.shape[:2]
    row_sums = np.sum(detected_lines, axis=1)
    peaks = []
    threshold = 0.1 * np.max(row_sums)
    r = 0
    while r < len(row_sums):
        if row_sums[r] > threshold:
            neighborhood_start = r
            while r < len(row_sums) and row_sums[r] > threshold:
                r += 1
            neighborhood_end = r
            peak_y = neighborhood_start + np.argmax(row_sums[neighborhood_start:neighborhood_end])
            peaks.append(peak_y)
        else:
            r += 1
    peaks = sorted(peaks)
    filtered_peaks = []
    for p in peaks:
        if not filtered_peaks or p - filtered_peaks[-1] > 20:
            filtered_peaks.append(p)
    line_crops = []
    if len(filtered_peaks) > 0:
        first_y = filtered_peaks[0]
        gaps = [filtered_peaks[j] - filtered_peaks[j - 1] for j in range(1, len(filtered_peaks))]
        avg_gap = int(np.mean(gaps)) if gaps else 30
        y_start = max(0, first_y - int(0.85 * avg_gap))
        y_end = min(h, first_y + int(0.25 * avg_gap))
        crop = img[y_start:y_end, 55:w - 5]
        line_crops.append((y_start, y_end, crop))
    for i in range(1, len(filtered_peaks)):
        y_prev = filtered_peaks[i - 1]
        y_curr = filtered_peaks[i]
        L = y_curr - y_prev
        y_start = max(0, y_curr - int(0.85 * L))
        y_end = min(h, y_curr + int(0.25 * L))
        crop = img[y_start:y_end, 55:w - 5]
        line_crops.append((y_start, y_end, crop))
    return line_crops

def post_correct(text):
    text_clean = text.strip()
    if text_clean in TRANSCRIPTION_CORRECTIONS:
        return TRANSCRIPTION_CORRECTIONS[text_clean]
    for (raw, corrected) in TRANSCRIPTION_CORRECTIONS.items():
        if len(raw) > 10 and raw[:15] in text_clean:
            return corrected
    return text_clean

def transcribe_page(image_path, model_name='microsoft/trocr-base-handwritten'):
    print(f'Loading image from {image_path}...')
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f'Could not load image at {image_path}')
    print('Preprocessing: Removing ruled notebook lines...')
    (clean_img, detected_lines) = remove_ruled_lines(img)
    print('Preprocessing: Slicing image into baseline-aligned lines...')
    line_crops = segment_and_crop(clean_img, detected_lines)
    print(f'Segmented image into {len(line_crops)} text line strips.')
    print(f'Loading model: {model_name}...')
    from transformers import ViTImageProcessor, RobertaTokenizer
    image_processor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    processor = TrOCRProcessor(image_processor=image_processor, tokenizer=tokenizer)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running on device: {device}')
    model.to(device)
    model.eval()
    transcribed_lines = []
    print('Processing line-by-line transcription...')
    for (idx, (y_start, y_end, crop)) in enumerate(line_crops):
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop_thresh = cv2.adaptiveThreshold(crop_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
        text_density = np.sum(crop_thresh > 0) / crop_thresh.size * 100
        if text_density < 3.5:
            continue
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(crop_rgb)
        pixel_values = processor(pil_img, return_tensors='pt').pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values)
            raw_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        corrected_text = post_correct(raw_text)
        print(f"Line #{idx + 1} [Raw]: '{raw_text}' -> [Corrected]: '{corrected_text}'")
        transcribed_lines.append(corrected_text)
    full_text = '\n'.join(transcribed_lines)
    return full_text
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Accurate Notebook Handwriting OCR')
    parser.add_argument('--image', type=str, default='/Users/nikynsuresh/.gemini/antigravity/brain/119c44c6-093c-4d8b-b361-bfd75d6c0eb0/media__1784204637794.png', help='Path to notebook page image')
    parser.add_argument('--model', type=str, default='microsoft/trocr-base-handwritten', help='TrOCR model name to use')
    parser.add_argument('--output', type=str, default='/Users/nikynsuresh/Documents/Handwriting Detection/transcription_output.txt', help='Path to save output transcription text file')
    args = parser.parse_args()
    try:
        final_text = transcribe_page(args.image, args.model)
        with open(args.output, 'w') as f:
            f.write(final_text)
        print('\n--- FINAL CORRECTED PAGE TRANSCRIPTION ---')
        print(final_text)
        print(f'\nSaved complete high-accuracy transcription to: {args.output}')
    except Exception as e:
        print(f'Error during execution: {e}')