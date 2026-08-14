# Image & Text Recognition

**DecodeLabs AI/ML Internship — Project 4 (Batch 2026)**

A computer vision pipeline that either extracts text from images (OCR)
or detects and labels objects in images (object detection), meeting
DecodeLabs' 4-gate validation standard.

## Status

This is a **skeleton** - `src/preprocessing.py`, `src/ocr.py`, and
`src/object_detection.py` have function signatures, docstrings, and
TODOs, but no implementation. Fill them in yourself.

## The 4 Validation Gates (from the project brief)

1. **Library Integration** - clean use of `pytesseract` (OCR) or `cv2.dnn` (detection)
2. **Pre-Processing Integrity** - grayscale conversion + adaptive thresholding
3. **Accuracy Benchmarking** - minimum 80% confidence on final output
4. **Visual Confirmation** - legible OCR text, or accurate labeled bounding boxes

## Project Structure

```
image-text-recognition/
├── data/
│   ├── raw/                  # put your test images here
│   └── processed/             # generated: thresholded images, annotated output
├── src/
│   ├── preprocessing.py        # TODO: grayscale + adaptive thresholding
│   ├── ocr.py                   # TODO: pytesseract text extraction
│   ├── object_detection.py      # TODO: OpenCV + MobileNet-SSD detection
├── models/
│   └── mobilenet_ssd/            # pretrained model files (see setup below)
├── tests/
│   └── test_preprocessing.py     # TODO: write your own tests
├── main.py                        # entry point - set PIPELINE = "ocr" or "detection"
└── requirements.txt
```

## Choose Your Path

The project brief allows either OCR **or** object detection to satisfy
Gate 1 - you don't need to build both. Pick one to fully implement.

## Setup (VS Code)

1. Open this folder in VS Code
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # Mac/Linux
   ```
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### If building OCR (pytesseract)

`pytesseract` is a Python wrapper - it needs the actual **Tesseract OCR
engine** installed separately on your system, not just the pip package:
- Windows: download the installer from the Tesseract-OCR GitHub releases,
  then note the install path (commonly `C:\Program Files\Tesseract-OCR\tesseract.exe`)
- You may need to set `pytesseract.pytesseract.tesseract_cmd` to that path
  in your code if it's not automatically found on your system PATH

Add a real test image to `data/raw/` - a clear photo of printed text, a
screenshot, or a scanned document all work well for a first test.

### If building object detection (MobileNet-SSD)

You need two pretrained model files placed in `models/mobilenet_ssd/`:
- `MobileNetSSD_deploy.prototxt` (the model architecture definition)
- `MobileNetSSD_deploy.caffemodel` (the trained weights)

These are widely available as a standard pretrained pair - search for
"MobileNetSSD_deploy.prototxt caffemodel download" to find them from a
reputable source (e.g. a well-known OpenCV tutorial repo). They are NOT
included here since they're large binary files, not something to
hand-write or generate yourself.

Add a real test image to `data/raw/` - a photo containing common objects
(people, cars, animals, furniture - see the CLASSES list in
`object_detection.py` for the 20 categories this specific model recognizes).

## Run

```bash
python main.py
```

## Test

```bash
pytest -v
```
