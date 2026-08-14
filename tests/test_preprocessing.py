import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import convert_to_grayscale, apply_adaptive_threshold
import numpy as np


def test_convert_to_grayscale_removes_color_channel():
    fake_color_image = np.zeros((4, 4, 3), dtype=np.uint8)
    gray = convert_to_grayscale(fake_color_image)
    assert gray.shape == (4, 4)


def test_threshold_produces_only_two_values():
    fake_gray_image = np.array([[10, 200], [50, 180]], dtype=np.uint8)
    thresh = apply_adaptive_threshold(fake_gray_image)
    unique_values = np.unique(thresh)
    assert set(unique_values).issubset({0, 255})