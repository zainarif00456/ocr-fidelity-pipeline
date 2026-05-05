"""Image preprocessing pipeline for OCR."""

import numpy as np
import cv2
from pathlib import Path
from typing import Union

from utils.image_utils import deskew_image


class ImagePreprocessor:
    """Handles all image preprocessing operations for OCR."""

    def __init__(self,
                 enable_deskew: bool = True,
                 enable_binarization: bool = True,
                 enable_denoising: bool = True,
                 enable_clahe: bool = True,
                 enable_stroke_normalization: bool = True,
                 enable_line_removal: bool = True):
        self.enable_deskew = enable_deskew
        self.enable_binarization = enable_binarization
        self.enable_denoising = enable_denoising
        self.enable_clahe = enable_clahe
        self.enable_stroke_normalization = enable_stroke_normalization
        self.enable_line_removal = enable_line_removal

    def _remove_ruling_lines(self, gray: np.ndarray) -> np.ndarray:
        """
        Remove notebook ruling lines and margin lines without damaging text strokes.

        Strategy: detect lines via morphological erosion with a kernel that is
        at least 1/3 of image width — only true ruling lines (nearly full-width)
        survive. Text strokes are much shorter and are not affected.
        """
        h, w = gray.shape

        # Otsu threshold to find dark regions
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Detect horizontal ruling lines (≥1/3 image width)
        min_line_width = max(w // 3, 50)
        horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_width, 1))
        h_lines = cv2.erode(binary, horiz_k, iterations=1)
        h_lines = cv2.dilate(h_lines, horiz_k, iterations=1)

        # Detect vertical margin line (≥1/10 image height)
        min_line_height = max(h // 10, 50)
        vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_height))
        v_lines = cv2.erode(binary, vert_k, iterations=1)
        v_lines = cv2.dilate(v_lines, vert_k, iterations=1)

        # Restore detected line positions to light background gray (220)
        # Using 220 instead of 255 avoids introducing sharp edges that CLAHE amplifies
        result = gray.copy()
        result[h_lines > 0] = 220
        result[v_lines > 0] = 220
        return result

    def _apply_pipeline(self, gray: np.ndarray) -> np.ndarray:
        """
        Apply preprocessing steps in optimal order for handwriting OCR.

        Step order:
          1. Line removal  — remove notebook ruling/margin lines on grayscale
                             before any other step so they don't interfere with
                             deskew angle detection or adaptive threshold blocks
          2. CLAHE         — local contrast boost on grayscale (before binarize)
          3. Denoise       — median filter on grayscale preserves stroke edges
          4. Deskew        — rotate on grayscale to avoid binary aliasing
          5. Binarize      — adaptive threshold tuned for uneven-ink handwriting
          6. Stroke norm   — one dilation pass to fill micro-gaps in thin strokes
                             (MORPH_OPEN intentionally excluded: erode+dilate
                              breaks thin handwriting strokes)
        """
        # Step 1: Remove notebook ruling lines and margin line
        if self.enable_line_removal:
            gray = self._remove_ruling_lines(gray)

        # Step 2: CLAHE — local contrast for uneven ink / illumination gradients
        if self.enable_clahe:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
            gray = clahe.apply(gray)

        # Step 3: Denoise — median filter removes scanner salt-and-pepper noise
        if self.enable_denoising:
            gray = cv2.medianBlur(gray, 3)

        # Step 4: Deskew — on grayscale before binarizing (avoids aliasing)
        if self.enable_deskew:
            gray = deskew_image(gray)

        # Step 5: Adaptive binarization tuned for handwriting
        # blockSize=51: large enough to span illumination gradients across page
        # C=15: high offset keeps faint strokes; standard C=2 washes them out
        if self.enable_binarization:
            gray = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                51, 15
            )

        # Step 6: Stroke normalization — one dilation fills micro-gaps in strokes
        if self.enable_stroke_normalization:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            gray = cv2.dilate(gray, kernel, iterations=1)

        return gray

    def preprocess_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """Load and preprocess an image for OCR."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        return self._apply_pipeline(gray)

    def preprocess_image_array(self, image: np.ndarray) -> np.ndarray:
        """Preprocess an image already loaded as numpy array."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        return self._apply_pipeline(gray)


def preprocess_image(image_path: Union[str, Path]) -> np.ndarray:
    """Standalone function: preprocess with all steps enabled."""
    return ImagePreprocessor(
        enable_deskew=True,
        enable_binarization=True,
        enable_denoising=True,
        enable_clahe=True,
        enable_stroke_normalization=True,
        enable_line_removal=True,
    ).preprocess_image(image_path)
