"""Find and read the number plate of a vehicle that broke a rule.

Plate localisation uses OpenCV (edges + contours with a plate-like aspect
ratio) inside the vehicle box, so no extra model is needed. Reading the text
uses EasyOCR if it is installed.
"""
import re

import cv2

_reader = None


def find_plate_region(vehicle_bgr):
    """Return the most plate-like rectangle (x, y, w, h) in the vehicle crop, or None."""
    if vehicle_bgr is None or vehicle_bgr.size == 0:
        return None
    gray = cv2.cvtColor(vehicle_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = gray.shape
    best, best_area = None, 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h == 0:
            continue
        ratio = w / h
        area = w * h
        # Indian plates are roughly 2:1 to 5:1 and sit in the lower half of the vehicle.
        if 2.0 <= ratio <= 5.5 and area > 0.005 * w_img * h_img and y > h_img * 0.35:
            if area > best_area:
                best, best_area = (x, y, w, h), area
    return best


def read_plate(vehicle_bgr):
    """Return the plate text, or None if it can't be read."""
    global _reader
    region = find_plate_region(vehicle_bgr)
    if region is None:
        return None
    x, y, w, h = region
    crop = vehicle_bgr[y:y + h, x:x + w]
    try:
        import easyocr
    except ImportError:
        return None
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False)
    text = "".join(t for _, t, conf in _reader.readtext(crop) if conf > 0.3)
    text = re.sub(r"[^A-Z0-9]", "", text.upper())
    return text or None
