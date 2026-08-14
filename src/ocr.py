"""OCR pipeline using pytesseract (Google's Tesseract OCR engine)."""

import os
import shutil

import pytesseract
from src.preprocessing import preprocess_image


def _configure_tesseract():
    """Set the Tesseract binary to the installed Windows location if needed."""
    if shutil.which("tesseract") is not None:
        return

    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\Faisal Malik\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in common_paths:
        if os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return

    # Fallback for manual installs when PATH is not refreshed yet.
    if os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


_configure_tesseract()


def extract_text(image_path: str) -> str:
    """Run OCR on a processed image and return the extracted text."""
    processed = preprocess_image(image_path)
    return pytesseract.image_to_string(processed, config="--psm 6").strip()


def extract_text_with_confidence(image_path: str) -> dict:
    """Run OCR and return the recognized text plus mean confidence."""
    processed = preprocess_image(image_path)
    data = pytesseract.image_to_data(
        processed,
        output_type=pytesseract.Output.DICT,
        config="--psm 6",
    )

    words = []
    confidences = []
    for text, conf in zip(data["text"], data["conf"]):
        cleaned = text.strip()
        if not cleaned:
            continue
        words.append(cleaned)
        try:
            conf_value = int(conf)
        except (TypeError, ValueError):
            continue
        if conf_value >= 0:
            confidences.append(conf_value)

    extracted_text = " ".join(words)
    if not confidences:
        confidence = 0.0
    else:
        confidence = sum(confidences) / len(confidences)

    return {"text": extracted_text, "confidence": confidence}
