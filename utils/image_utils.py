"""Utility functions for image processing and OCR."""

import numpy as np
import cv2
from typing import Tuple


def get_image_angle(image: np.ndarray) -> float:
    """
    Detect skew angle using horizontal projection profile method.

    More reliable than Hough lines for handwriting: projects pixel rows
    and finds the angle that maximises variance (sharpest text lines).
    Falls back to Hough if projection profile gives no signal.
    """
    # Try projection profile method first
    angle = _projection_profile_angle(image)
    if angle is not None:
        return angle

    # Fallback: Hough lines (less reliable for handwriting)
    return _hough_angle(image)


def _projection_profile_angle(image: np.ndarray,
                               angle_range: float = 10.0,
                               step: float = 0.5) -> float | None:
    """
    Find skew angle by rotating and maximising row-projection variance.

    Handwriting lines produce sharp peaks in row projection when aligned.
    Range ±10° covers typical document skew.
    """
    # Binarize for projection
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    best_angle = 0.0
    best_variance = -1.0
    h, w = binary.shape
    center = (w // 2, h // 2)

    angles = np.arange(-angle_range, angle_range + step, step)
    if len(angles) == 0:
        return None

    for angle in angles:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        projection = np.sum(rotated, axis=1).astype(np.float64)
        variance = np.var(projection)
        if variance > best_variance:
            best_variance = variance
            best_angle = angle

    # If variance is near zero the image has no detectable lines
    if best_variance < 1e3:
        return None

    return best_angle


def _hough_angle(image: np.ndarray) -> float:
    """Hough line fallback for skew detection."""
    edges = cv2.Canny(image, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100,
                             minLineLength=50, maxLineGap=10)

    if lines is None or len(lines) == 0:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
        angles.append(angle)

    median_angle = float(np.median(angles))
    if median_angle > 45:
        median_angle -= 90
    elif median_angle < -45:
        median_angle += 90

    return median_angle


def deskew_image(image: np.ndarray) -> np.ndarray:
    """
    Rotate image to correct skew.

    Threshold: only correct if |angle| > 0.3°. This avoids unnecessary
    rotation artifacts on images that are already well-aligned.
    Upper bound: ignore angles > 45° (almost certainly a detection error).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    angle = get_image_angle(gray)

    # Ignore implausible or negligible angles
    if abs(angle) < 0.3 or abs(angle) > 45:
        return image

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rotation_matrix, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    return rotated


def detect_and_remove_headers(image: np.ndarray, max_header_lines: int = 3) -> np.ndarray:
    """
    Blank out the top 15% of the image (typical header region).

    Args:
        image: Image array
        max_header_lines: unused, kept for API compatibility

    Returns:
        Image with header region set to white
    """
    h, w = image.shape[:2]
    header_height = int(h * 0.15)
    result = image.copy()
    result[:header_height] = 255
    return result


def calculate_text_density(image: np.ndarray, region_height: int = 50) -> np.ndarray:
    """
    Calculate dark-pixel density per horizontal band.

    Args:
        image: Grayscale image
        region_height: Band height in pixels

    Returns:
        Array of density values (0–1) per band
    """
    h, w = image.shape[:2]
    num_regions = h // region_height
    densities = []

    for i in range(num_regions):
        start = i * region_height
        end = min(start + region_height, h)
        region = image[start:end, :]
        dark_pixels = int(np.sum(region < 128))
        total_pixels = (end - start) * w
        densities.append(dark_pixels / total_pixels)

    return np.array(densities)
