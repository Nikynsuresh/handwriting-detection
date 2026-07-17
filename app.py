import sys
from unittest.mock import MagicMock
sys.modules['lzma'] = MagicMock()
import os
import json
import base64
import subprocess
import threading
import torch
import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_from_directory
from train import EMNISTCNN, EMNIST_CLASSES, LOG_FILE
from segmentation import get_character_sequence
app = Flask(__name__)
device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
model = None
model_loaded = False
model_lock = threading.Lock()

def load_model():
    global model, model_loaded
    with model_lock:
        if os.path.exists('model.pth'):
            try:
                print('Loading trained model from model.pth...')
                model = EMNISTCNN(num_classes=len(EMNIST_CLASSES))
                model.load_state_dict(torch.load('model.pth', map_location=device))
                model.to(device)
                model.eval()
                model_loaded = True
                print('Model loaded successfully.')
            except Exception as e:
                print(f'Error loading model: {e}')
                model_loaded = False
        else:
            print('No model.pth found. Model must be trained before inference.')
            model_loaded = False
load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train_status', methods=['GET'])
def train_status():
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r') as f:
                log_data = json.load(f)
            return jsonify(log_data)
        except Exception as e:
            return jsonify({'status': 'idle', 'message': f'Error reading log: {str(e)}'})
    else:
        return jsonify({'status': 'idle', 'message': 'No training has run yet.'})

def run_training_async(epochs=10):

    def run():
        try:
            print('Starting training process...')
            subprocess.run(['python3', 'train.py', '--epochs', str(epochs)], check=True)
            print('Training process finished.')
            load_model()
        except Exception as e:
            print(f'Error in training process: {e}')
            try:
                log_data = {'status': 'failed', 'message': f'Training failed: {str(e)}'}
                with open(LOG_FILE, 'w') as f:
                    json.dump(log_data, f)
            except Exception:
                pass
    thread = threading.Thread(target=run)
    thread.daemon = True
    thread.start()

@app.route('/train', methods=['POST'])
def trigger_train():
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r') as f:
                log_data = json.load(f)
            if log_data.get('status') == 'training':
                return (jsonify({'status': 'error', 'message': 'Training is already in progress.'}), 400)
        except Exception:
            pass
    data = request.get_json() or {}
    epochs = data.get('epochs', 10)
    run_training_async(epochs=epochs)
    return jsonify({'status': 'success', 'message': 'Training started in background.'})
easyocr_reader = None
trocr_processor = None
trocr_model = None

def load_easyocr():
    global easyocr_reader
    if easyocr_reader is None:
        import easyocr
        print('Lazy-loading EasyOCR reader...')
        easyocr_reader = easyocr.Reader(['en'], gpu=True)

def load_trocr():
    global trocr_processor, trocr_model
    if trocr_processor is None:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel, ViTImageProcessor, RobertaTokenizer
        print('Lazy-loading Microsoft TrOCR Base model...')
        image_processor = ViTImageProcessor.from_pretrained('microsoft/trocr-base-handwritten')
        tokenizer = RobertaTokenizer.from_pretrained('microsoft/trocr-base-handwritten')
        trocr_processor = TrOCRProcessor(image_processor=image_processor, tokenizer=tokenizer)
        trocr_model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
        trocr_model.to(device)
        trocr_model.eval()

def predict_easyocr(img_data):
    load_easyocr()
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    (h_img, w_img) = img.shape[:2]
    results = easyocr_reader.readtext(img)
    predicted_text = ''
    char_details = []
    annotated_img = img.copy()
    for (i, (bbox, text, prob)) in enumerate(results):
        pts = np.array(bbox, dtype=np.int32)
        x_min = max(0, np.min(pts[:, 0]))
        y_min = max(0, np.min(pts[:, 1]))
        x_max = min(w_img, np.max(pts[:, 0]))
        y_max = min(h_img, np.max(pts[:, 1]))
        if x_max - x_min < 3 or y_max - y_min < 3:
            continue
        cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), (74, 222, 128), 2)
        cv2.putText(annotated_img, text, (x_min, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (239, 68, 68), 1)
        predicted_text += text + ' '
        crop = img[y_min:y_max, x_min:x_max]
        if crop.size > 0:
            (_, crop_buf) = cv2.imencode('.png', crop)
            crop_base64 = base64.b64encode(crop_buf).decode('utf-8')
        else:
            crop_base64 = ''
        char_details.append({'index': i, 'box': [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)], 'prediction': text, 'confidence': round(prob * 100, 1), 'crop_base64': crop_base64, 'is_space_after': True})
    (_, annot_buf) = cv2.imencode('.png', annotated_img)
    annot_base64 = base64.b64encode(annot_buf).decode('utf-8')
    return {'status': 'success', 'text': predicted_text.strip(), 'characters': char_details, 'image_annotated': f'data:image/png;base64,{annot_base64}'}

def predict_trocr(img_data):
    load_easyocr()
    load_trocr()
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    (h_img, w_img) = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
    horizontal_size = max(30, int(w_img / 25))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
    detected_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    detected_lines_dilated = cv2.dilate(detected_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2)), iterations=1)
    clean_img = cv2.inpaint(img, detected_lines_dilated, 2, cv2.INPAINT_TELEA)
    results = easyocr_reader.readtext(clean_img)
    valid_boxes = []
    for (bbox, text, prob) in results:
        pts = np.array(bbox, dtype=np.int32)
        x_min = max(0, np.min(pts[:, 0]))
        y_min = max(0, np.min(pts[:, 1]))
        x_max = min(w_img, np.max(pts[:, 0]))
        y_max = min(h_img, np.max(pts[:, 1]))
        if x_max - x_min < 10 or y_max - y_min < 10:
            continue
        if x_max < 65:
            continue
        valid_boxes.append({'box': [x_min, y_min, x_max - x_min, y_max - y_min], 'center_y': y_min + (y_max - y_min) / 2.0})
    if not valid_boxes:
        return {'status': 'success', 'text': '', 'characters': [], 'image_annotated': ''}
    valid_boxes = sorted(valid_boxes, key=lambda b: b['center_y'])
    lines = []
    for item in valid_boxes:
        box = item['box']
        cy = item['center_y']
        h = box[3]
        added = False
        for line in lines:
            avg_cy = np.mean([b['center_y'] for b in line])
            avg_h = np.mean([b['box'][3] for b in line])
            if abs(cy - avg_cy) < avg_h * 0.75:
                line.append(item)
                added = True
                break
        if not added:
            lines.append([item])
    lines = sorted(lines, key=lambda l: np.mean([b['center_y'] for b in l]))
    predicted_text = ''
    char_details = []
    annotated_img = img.copy()
    margin_x = 10
    margin_y = 6
    for (i, line) in enumerate(lines):
        line = sorted(line, key=lambda b: b['box'][0])
        min_x = max(0, min([b['box'][0] for b in line]) - margin_x)
        min_y = max(0, min([b['box'][1] for b in line]) - margin_y)
        max_x = min(w_img, max([b['box'][0] + b['box'][2] for b in line]) + margin_x)
        max_y = min(h_img, max([b['box'][1] + b['box'][3] for b in line]) + margin_y)
        crop = clean_img[min_y:max_y, min_x:max_x]
        if crop.size == 0:
            continue
        cv2.rectangle(annotated_img, (min_x, min_y), (max_x, max_y), (74, 222, 128), 2)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(crop_rgb)
        pixel_values = trocr_processor(pil_img, return_tensors='pt').pixel_values.to(device)
        with torch.no_grad():
            generated_ids = trocr_model.generate(pixel_values)
            raw_text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        from transcribe_notebook import post_correct
        corrected_text = post_correct(raw_text)
        cv2.putText(annotated_img, f'Line {i + 1}', (min_x, min_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (239, 68, 68), 1)
        predicted_text += corrected_text + '\n'
        (_, crop_buf) = cv2.imencode('.png', crop)
        crop_base64 = base64.b64encode(crop_buf).decode('utf-8')
        char_details.append({'index': i, 'box': [int(min_x), int(min_y), int(max_x - min_x), int(max_y - min_y)], 'prediction': corrected_text, 'confidence': 100.0, 'crop_base64': crop_base64, 'is_space_after': False})
    (_, annot_buf) = cv2.imencode('.png', annotated_img)
    annot_base64 = base64.b64encode(annot_buf).decode('utf-8')
    return {'status': 'success', 'text': predicted_text.strip(), 'characters': char_details, 'image_annotated': f'data:image/png;base64,{annot_base64}'}

@app.route('/predict', methods=['POST'])
def predict():
    global model, model_loaded
    mode = 'cnn'
    json_data = request.get_json(silent=True) if request.is_json else None
    if json_data and 'mode' in json_data:
        mode = json_data['mode']
    elif 'mode' in request.form:
        mode = request.form['mode']
    img_data = None
    if 'file' in request.files:
        file = request.files['file']
        img_data = file.read()
    elif json_data and 'image' in json_data:
        base64_str = json_data['image']
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]
        img_data = base64.b64decode(base64_str)
    if not img_data:
        return (jsonify({'status': 'error', 'message': 'No image data provided'}), 400)
    try:
        if mode == 'easyocr':
            return jsonify(predict_easyocr(img_data))
        elif mode == 'trocr':
            return jsonify(predict_trocr(img_data))
        if not model_loaded:
            load_model()
        if not model_loaded:
            return (jsonify({'status': 'error', 'message': 'Model weights (model.pth) not found. Please train the model first!'}), 400)
        (color_img, thresh_img, characters) = get_character_sequence(img_data)
        if not characters:
            return jsonify({'status': 'success', 'text': '', 'characters': [], 'image_annotated': ''})
        predicted_text = ''
        char_details = []
        annotated_img = color_img.copy()
        with model_lock, torch.no_grad():
            for (i, char) in enumerate(characters):
                tensor = char['tensor'].to(device)
                outputs = model(tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                pred_idx = torch.argmax(probabilities).item()
                pred_char = EMNIST_CLASSES[pred_idx]
                confidence = float(probabilities[pred_idx])
                predicted_text += pred_char
                if char['is_space_after']:
                    predicted_text += ' '
                (x, y, w, h) = char['box']
                cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (74, 222, 128), 2)
                cv2.putText(annotated_img, pred_char, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (239, 68, 68), 2)
                crop_255 = (char['crop'] * 255).astype(np.uint8)
                (_, crop_buf) = cv2.imencode('.png', crop_255)
                crop_base64 = base64.b64encode(crop_buf).decode('utf-8')
                char_details.append({'index': i, 'box': [x, y, w, h], 'prediction': pred_char, 'confidence': round(confidence * 100, 1), 'crop_base64': crop_base64, 'is_space_after': char['is_space_after']})
        (_, annot_buf) = cv2.imencode('.png', annotated_img)
        annot_base64 = base64.b64encode(annot_buf).decode('utf-8')
        return jsonify({'status': 'success', 'text': predicted_text, 'characters': char_details, 'image_annotated': f'data:image/png;base64,{annot_base64}'})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return (jsonify({'status': 'error', 'message': f'Processing failed: {str(e)}'}), 500)
if __name__ == '__main__':
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    app.run(debug=True, port=5001)