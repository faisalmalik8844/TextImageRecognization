"""
Image pre-processing: grayscale conversion + adaptive thresholding.

This is Gate 2 of Project 4's validation checklist ("Pre-Processing
Integrity") and is required regardless of whether you build OCR or
object detection - both pipelines benefit from clean, high-contrast input.

YOUR TASK: implement every function below.
"""

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Load an image from disk as a NumPy array in OpenCV's BGR format."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    return image


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to a single-channel grayscale image."""
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Expected a 2D grayscale or 3-channel BGR image, got shape {image.shape}")


def apply_adaptive_threshold(gray_image: np.ndarray) -> np.ndarray:
    """Use Otsu thresholding to force the image into pure black and white."""
    if gray_image.ndim != 2:
        raise ValueError(f"Expected a grayscale image, got shape {gray_image.shape}")
    _, thresholded = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresholded


def preprocess_image(path: str) -> np.ndarray:
    """Run the full preprocessing pipeline: load -> grayscale -> threshold."""
    image = load_image(path)
    gray = convert_to_grayscale(image)
    return apply_adaptive_threshold(gray)
