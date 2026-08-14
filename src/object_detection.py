"""
Object detection pipeline using OpenCV's DNN module with a pretrained
MobileNet-SSD model.

Satisfies Gate 1 (Library Integration) if you choose object detection
over OCR. Requires the MobileNet-SSD .prototxt and .caffemodel files -
see README for where to get them.

YOUR TASK: implement every function below.
"""

import cv2
import numpy as np

PROTOTXT_PATH = "models/mobilenet_ssd/MobileNetSSD_deploy.prototxt"
MODEL_PATH = "models/mobilenet_ssd/MobileNetSSD_deploy.caffemodel"
CONFIDENCE_THRESHOLD = 0.80  # Gate 3's minimum, matching the PDF's 80% rule

# MobileNet-SSD's 20 trained object classes, in the exact order the model
# expects (index 0 is background, not a real object).
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
    "tvmonitor",
]


def load_model():
    """
    Load the pretrained MobileNet-SSD model.

    TODO:
    - Use cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
    - Return the loaded network
    """
    raise NotImplementedError


def detect_objects(image_path: str, net) -> list:
    """
    Run object detection on an image and return a list of detections that
    pass the 80% confidence gate.

    TODO:
    - Load the original (non-thresholded) color image - object detection
      needs color information, unlike OCR which works better on
      thresholded black-and-white text
    - Build a "blob" from the image using cv2.dnn.blobFromImage() (look up
      the typical size/scale/mean values used for MobileNet-SSD - this is
      a well-documented standard preprocessing step for this specific model)
    - Set it as input to the network and run net.forward()
    - Loop through the raw detections. For each one:
        - extract the confidence score
        - if confidence >= CONFIDENCE_THRESHOLD, extract the class label
          and bounding box coordinates (matching the PDF's "Anatomy of a
          Bounding Box" slide: origin point + width/height), scaled back
          up to the original image's actual pixel dimensions
    - Return a list of dicts, e.g. {"label": ..., "confidence": ..., "box": (x, y, w, h)}
    """
    raise NotImplementedError


def draw_detections(image_path: str, detections: list, output_path: str) -> None:
    """
    Draw labeled bounding boxes on the image and save it - this is
    Gate 4 (Visual Confirmation).

    TODO:
    - Load the original color image again
    - For each detection, draw a rectangle (cv2.rectangle) and a text
      label showing the class name and confidence (cv2.putText)
    - Save the annotated image with cv2.imwrite(output_path, image)
    """
    raise NotImplementedError
