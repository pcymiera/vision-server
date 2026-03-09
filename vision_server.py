"""
Vision Server - Health Reading OCR API
========================================
Flask server that receives images from Unity and returns
weight scale / blood pressure readings using EasyOCR.

Endpoints:
  POST /ocr          - General OCR scan (auto-detect device type)
  POST /ocr/weight   - Force weight scale mode
  POST /ocr/bp       - Force blood pressure mode
  GET  /health       - Health check

Usage:
  python vision_server.py
  (runs on http://0.0.0.0:5000)
"""

from flask import Flask, request, jsonify
import cv2
import numpy as np
import re
import easyocr
import time

app = Flask(__name__)

# Initialize EasyOCR once
print("Initializing EasyOCR...")
reader = easyocr.Reader(['en'], gpu=False)
print("EasyOCR ready.")

# ================== HELPER FUNCTIONS ==================
def classify_bp(systolic, diastolic):
    if systolic >= 180 or diastolic >= 120:
        return "HYPERTENSIVE CRISIS", (0, 0, 255)
    if systolic >= 140 or diastolic >= 90:
        return "HIGH BP STAGE 2", (0, 80, 255)
    if systolic >= 130 or diastolic >= 80:
        return "HIGH BP STAGE 1", (0, 150, 255)
    if systolic >= 120:
        return "ELEVATED", (0, 220, 255)
    return "NORMAL", (0, 255, 0)

def get_bbox_center(bbox):
    return (sum(p[0] for p in bbox) / 4, sum(p[1] for p in bbox) / 4)

def get_bbox_y_range(bbox):
    ys = [p[1] for p in bbox]
    return min(ys), max(ys)

def is_same_row(bbox1, bbox2, tolerance=0.5):
    y1_min, y1_max = get_bbox_y_range(bbox1)
    y2_min, y2_max = get_bbox_y_range(bbox2)
    height = max(y1_max - y1_min, y2_max - y2_min, 1)
    overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
    return overlap > height * tolerance

def preprocess_for_lcd(frame):
    """Generate enhanced versions of the frame for better OCR on LCD screens."""
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    processed = []
    # 1. CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    processed.append(clahe.apply(gray))
    # 2. Adaptive threshold
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    processed.append(cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 11, 2))
    # 3. High contrast + Otsu
    high = cv2.convertScaleAbs(gray, alpha=2.0, beta=-50)
    _, otsu = cv2.threshold(high, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed.append(otsu)
    # 4. Inverted if dark background
    if np.mean(gray) < 127:
        processed.append(cv2.bitwise_not(gray))
    return processed

def find_number_near_label(label_bbox, detections, expected_range=(0, 999), max_distance=300):
    label_cx, _ = get_bbox_center(label_bbox)
    best_val, best_bbox, best_dist = None, None, max_distance
    for bbox, text, prob in detections:
        if prob < 0.1:
            continue
        numbers = re.findall(r'\d+\.?\d*', text)
        if not numbers or not is_same_row(label_bbox, bbox, tolerance=0.3):
            continue
        num_cx, _ = get_bbox_center(bbox)
        dist = abs(num_cx - label_cx)
        if dist > best_dist:
            continue
        for num_str in numbers:
            try:
                val = float(num_str) if '.' in num_str else int(num_str)
            except:
                continue
            if expected_range[0] <= val <= expected_range[1]:
                best_val, best_bbox, best_dist = val, bbox, dist
                break
    return best_val, best_bbox

def parse_readings(ocr_results):
    """Parse OCR results into a reading dict. Returns (type, data) or (None, None)."""
    all_text = " ".join([t for (_, t, p) in ocr_results if p > 0.1])

    # Find labels
    sys_bbox = dia_bbox = pul_bbox = kg_bbox = lbs_bbox = None
    for bbox, text, prob in ocr_results:
        t = text.upper().strip()
        if prob > 0.1:
            if 'SYS' in t or 'SYSTOLIC' in t:   sys_bbox = bbox
            elif 'DIA' in t or 'DIASTOLIC' in t: dia_bbox = bbox
            elif 'PUL' in t or 'PULSE' in t or 'BPM' in t: pul_bbox = bbox
            elif 'KG' in t or 'KILOGRAM' in t:   kg_bbox = bbox
            elif 'LB' in t or 'LBS' in t:        lbs_bbox = bbox

    # --- Blood Pressure ---
    if sys_bbox and dia_bbox:
        s, _ = find_number_near_label(sys_bbox, ocr_results, (60, 250))
        d, _ = find_number_near_label(dia_bbox, ocr_results, (30, 150))
        if s and d and s > d:
            pulse = None
            if pul_bbox:
                p, _ = find_number_near_label(pul_bbox, ocr_results, (30, 200))
                if p and p not in (s, d): pulse = p
            cat, color = classify_bp(int(s), int(d))
            return "blood_pressure", {
                "systolic": int(s),
                "diastolic": int(d),
                "pulse": int(pulse) if pulse else None,
                "category": cat
            }

    # --- Weight by label ---
    if kg_bbox:
        v, _ = find_number_near_label(kg_bbox, ocr_results, (1.0, 300.0))
        if v:
            return "weight_scale", {
                "weight": round(v, 1),
                "unit": "kg",
                "converted_value": round(v * 2.20462, 1),
                "converted_unit": "lbs"
            }
    if lbs_bbox:
        v, _ = find_number_near_label(lbs_bbox, ocr_results, (2.0, 660.0))
        if v:
            return "weight_scale", {
                "weight": round(v, 1),
                "unit": "lbs",
                "converted_value": round(v * 0.453592, 1),
                "converted_unit": "kg"
            }

    # --- Fallback: text patterns ---
    # BP pattern: 120/80
    slash = re.search(r'(\d{2,3})\s*/\s*(\d{2,3})', all_text)
    if slash:
        s, d = int(slash.group(1)), int(slash.group(2))
        if 60 <= s <= 250 and 30 <= d <= 150 and s > d:
            cat, _ = classify_bp(s, d)
            return "blood_pressure", {
                "systolic": s, "diastolic": d,
                "pulse": None, "category": cat
            }

    # Weight pattern: 72.5 kg
    kg_m = re.search(r'(\d{1,3}(?:\.\d{1,2})?)\s*(?:KG|kg)', all_text)
    if kg_m:
        w = float(kg_m.group(1))
        if 1 <= w <= 300:
            return "weight_scale", {
                "weight": round(w, 1), "unit": "kg",
                "converted_value": round(w * 2.20462, 1),
                "converted_unit": "lbs"
            }
    lb_m = re.search(r'(\d{1,3}(?:\.\d{1,2})?)\s*(?:LBS?|lbs?)', all_text)
    if lb_m:
        w = float(lb_m.group(1))
        if 2 <= w <= 660:
            return "weight_scale", {
                "weight": round(w, 1), "unit": "lbs",
                "converted_value": round(w * 0.453592, 1),
                "converted_unit": "kg"
            }

    # --- Last resort: find any plausible weight number ---
    best_weight = None
    best_prob = 0
    for bbox, text, prob in ocr_results:
        if prob < 0.15:
            continue
        for num_str in re.findall(r'\d+\.?\d*', text):
            try:
                val = float(num_str)
            except:
                continue
            if 1.0 <= val <= 300.0 and prob > best_prob:
                best_weight = val
                best_prob = prob

    if best_weight is not None:
        return "weight_scale", {
            "weight": round(best_weight, 1), "unit": "kg",
            "converted_value": round(best_weight * 2.20462, 1),
            "converted_unit": "lbs"
        }

    return None, None

def resize_for_ocr(frame, max_size=640):
    """Resize image to max_size for faster OCR while keeping aspect ratio."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_size:
        return frame
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

def run_ocr(frame):
    """Run OCR on a frame (with preprocessing) and return parsed results."""
    # Resize for speed
    frame = resize_for_ocr(frame, max_size=640)

    results = reader.readtext(frame)

    # Try to parse from initial results first
    reading = parse_readings(results)
    if reading[0] is not None:
        return reading, results

    # Only run preprocessed versions if first pass failed
    for pf in preprocess_for_lcd(frame):
        try:
            seen = set(t for _, t, _ in results)
            for bbox, text, prob in reader.readtext(pf):
                if text not in seen and prob > 0.2:
                    results.append((bbox, text, prob))
                    seen.add(text)
        except:
            pass

    return parse_readings(results), results

def decode_image(file):
    """Decode an uploaded file into an OpenCV frame."""
    img_array = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return frame


# ================== API ENDPOINTS ==================

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok", "message": "Vision server is running"})


@app.route('/ocr', methods=['POST'])
def process_ocr():
    """
    General OCR endpoint. Auto-detects device type.
    Accepts: multipart/form-data with 'file' field (image)
    Returns: JSON with device_type and reading data
    """
    if 'file' not in request.files:
        return jsonify({"error": "No image received"}), 400

    frame = decode_image(request.files['file'])
    if frame is None:
        return jsonify({"error": "Could not decode image"}), 400

    start = time.time()
    (device_type, reading), raw_results = run_ocr(frame)
    elapsed = time.time() - start

    if device_type and reading:
        return jsonify({
            "success": True,
            "device_type": device_type,
            "reading": reading,
            "processing_time_ms": round(elapsed * 1000),
            "raw_text_count": len(raw_results)
        })

    return jsonify({
        "success": False,
        "device_type": None,
        "reading": None,
        "processing_time_ms": round(elapsed * 1000),
        "raw_text_count": len(raw_results) if raw_results else 0
    })


@app.route('/ocr/weight', methods=['POST'])
def process_weight():
    """Force weight scale parsing."""
    if 'file' not in request.files:
        return jsonify({"error": "No image received"}), 400

    frame = decode_image(request.files['file'])
    if frame is None:
        return jsonify({"error": "Could not decode image"}), 400

    start = time.time()
    (device_type, reading), _ = run_ocr(frame)
    elapsed = time.time() - start

    if device_type == "weight_scale" and reading:
        return jsonify({
            "success": True,
            "device_type": "weight_scale",
            "reading": reading,
            "processing_time_ms": round(elapsed * 1000)
        })

    return jsonify({
        "success": False,
        "device_type": None,
        "reading": None,
        "processing_time_ms": round(elapsed * 1000)
    })


@app.route('/ocr/bp', methods=['POST'])
def process_bp():
    """Force blood pressure parsing."""
    if 'file' not in request.files:
        return jsonify({"error": "No image received"}), 400

    frame = decode_image(request.files['file'])
    if frame is None:
        return jsonify({"error": "Could not decode image"}), 400

    start = time.time()
    (device_type, reading), _ = run_ocr(frame)
    elapsed = time.time() - start

    if device_type == "blood_pressure" and reading:
        return jsonify({
            "success": True,
            "device_type": "blood_pressure",
            "reading": reading,
            "processing_time_ms": round(elapsed * 1000)
        })

    return jsonify({
        "success": False,
        "device_type": None,
        "reading": None,
        "processing_time_ms": round(elapsed * 1000)
    })


@app.route('/ocr/simple', methods=['POST'])
def process_ocr_simple():
    """
    Simple endpoint that returns a plain text string (legacy format).
    For backward compatibility with existing Unity code.
    """
    if 'file' not in request.files:
        return "No image received", 400

    frame = decode_image(request.files['file'])
    if frame is None:
        return "Could not decode image", 400

    (device_type, reading), _ = run_ocr(frame)

    if device_type == "blood_pressure":
        pulse_str = f" PUL:{reading['pulse']}" if reading.get('pulse') else ""
        return f"BP:{reading['systolic']}/{reading['diastolic']}{pulse_str} ({reading['category']})"
    elif device_type == "weight_scale":
        return f"WEIGHT:{reading['weight']} {reading['unit']}"

    return "NO_DATA"


if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    print("\n" + "=" * 50)
    print("  Vision Server - Health Reading OCR")
    print("=" * 50)
    print("Endpoints:")
    print("  POST /ocr          - Auto-detect (JSON)")
    print("  POST /ocr/weight   - Weight only (JSON)")
    print("  POST /ocr/bp       - BP only (JSON)")
    print("  POST /ocr/simple   - Plain text (legacy)")
    print("  GET  /health       - Health check")
    print("=" * 50 + "\n")
    app.run(host='0.0.0.0', port=port, debug=False)