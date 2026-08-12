# Automatic Number Plate Recognition (ANPR) System

> **Internship Project Submission**  
> **Domain:** Computer Vision | Deep Learning | Optical Character Recognition (OCR)  
> **Author:** [Your Name]

---

## 📌 Project Overview

This project implements an automated, end-to-end **Automatic Number Plate Recognition (ANPR)** pipeline. The system localizes vehicle license plates from input images using YOLOv8, applies targeted OpenCV image-processing techniques, extracts text using EasyOCR, and logs recognition history with timestamps into an SQLite database.

### Workflow Pipeline
1. **Input Image** → Source vehicle image provided to the system.
2. **YOLOv8 Plate Detection** → Custom model detects and crops the license plate region.
3. **OpenCV Preprocessing** → Image converted to grayscale, filtered, and thresholded for OCR.
4. **EasyOCR Engine** → Alphanumeric character extraction from processed region.
5. **Post-Processing & RegEx** → Character sanitization and confidence validation.
6. **SQLite Database** → Transaction history saved to `vehicle_logs.db`.

---

## 🛠️ Tech Stack & Dependencies

| Component | Technology | Role / Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core development environment |
| **Detection Model** | YOLOv8 (Ultralytics) | Custom model (`license_plate_detector.pt`) for plate localization |
| **Image Processing** | OpenCV | Image cropping, grayscale conversion, and noise filtering |
| **OCR Engine** | EasyOCR | Multi-font extraction of alphanumeric characters |
| **Database** | SQLite3 | Embedded storage for structured detection logs |

---

## 📁 Project Structure

```text
ANPR_project/
├── anpr_system.py             # Main execution pipeline script
├── license_plate_detector.pt  # Fine-tuned YOLO weights for plate detection
├── vehicle_logs.db            # SQLite database storing recognition history
├── car_sample.jpg             # Test sample image
├── requirements.txt           # Project dependencies
├── .gitignore                 # Git tracking exclusion rules
└── README.md                  # Project documentation

🚀 Setup & Execution Guide
1. Environment Setup

Clone the repository and set up a Python virtual environment:

# Clone the repository
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name

# Create and activate virtual environment
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate

2. Install Requirements

Install all required libraries using the requirements file:

pip install -r requirements.txt

3. Run Detection

Execute the primary pipeline on a test image:

python anpr_system.py

🔧 Features & Optimizations

    Targeted Plate Bounding: Utilizes fine-tuned YOLO weights (license_plate_detector.pt) for precise license plate localization.

    Confidence Filtering: Configurable confidence thresholds prevent false positive logging.

    Data Sanitization: Regular expression parsing strips noise and non-alphanumeric artifacts prior to database insertion.