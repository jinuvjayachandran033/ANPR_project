import cv2
import easyocr
import re
import sqlite3
import numpy as np
from datetime import datetime
from ultralytics import YOLO

# ==========================================
# 1. DATABASE SETUP
# ==========================================
def init_db():
    """Initialize SQLite database to store detections."""
    conn = sqlite3.connect("vehicle_logs.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            plate_number TEXT,
            confidence REAL
        )
    ''')
    conn.commit()
    conn.close()

def log_detection(plate_text, confidence):
    """Log valid license plate detections to the database."""
    conn = sqlite3.connect("vehicle_logs.db")
    cursor = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO detection_logs (timestamp, plate_number, confidence) VALUES (?, ?, ?)",
        (now, plate_text, float(confidence))
    )
    conn.commit()
    conn.close()
    print(f" [DB LOGGED] {now} | Plate: {plate_text} | Conf: {confidence:.2f}")

# ==========================================
# 2. IMAGE PREPROCESSING & POST-PROCESSING
# ==========================================
def preprocess_crop(crop_img):
    """Apply OpenCV preprocessing to sharpen text features."""
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    thresh = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    return thresh

def clean_ocr_text(text):
    """Clean OCR output and apply standard string rules."""
    clean_text = re.sub(r'[^A-Za-z0-9]', '', text).upper()
    if 5 <= len(clean_text) <= 12:
        return clean_text
    return None

# ==========================================
# 3. MAIN ANPR PIPELINE
# ==========================================
class ANPRSystem:
    def __init__(self, model_path="yolov8n.pt"):
        print("[INFO] Loading YOLO model...")
        self.detector = YOLO(model_path)
        
        print("[INFO] Initializing EasyOCR Engine...")
        self.ocr = easyocr.Reader(['en'], gpu=False)

    def process_image(self, image_path, display=True):
        image = cv2.imread(image_path)
        if image is None:
            print(f"[ERROR] Could not load image at {image_path}")
            return

        results = self.detector(image)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            if conf < 0.2:
                continue

            plate_crop = image[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue

            processed_crop = preprocess_crop(plate_crop)
            ocr_results = self.ocr.readtext(processed_crop)

            for bbox, text, ocr_conf in ocr_results:
                cleaned_text = clean_ocr_text(text)
                
                if cleaned_text and ocr_conf > 0.15:
                    log_detection(cleaned_text, ocr_conf)

                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        image, f"{cleaned_text} ({ocr_conf:.2f})", 
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (0, 255, 0), 2
                    )

        if display:
            cv2.imshow("ANPR System Result", image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

# ==========================================
# 4. EXECUTION
# ==========================================
if __name__ == "__main__":
    init_db()
    anpr = ANPRSystem(model_path="license_plate_detector.pt")  # Ensure you have a trained YOLO model for license plates
    
    sample_image_path = "car_sample_2.jpg" 
    print(f"\n[INFO] Processing image: {sample_image_path}")
    anpr.process_image(sample_image_path, display=True)