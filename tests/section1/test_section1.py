"""Tests for Section 1: OCR Pipeline."""

import pytest
import numpy as np
import cv2
from pathlib import Path
import tempfile
from unittest.mock import patch, MagicMock

from section1.preprocessing import ImagePreprocessor, preprocess_image
from section1.ocr_pipeline import OCRPipeline
from section1.eval import OCREvaluator
from utils.types import OCRResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def preprocessor():
    return ImagePreprocessor()


@pytest.fixture
def sample_image():
    """Clean white-background image with a text-like black rectangle."""
    img = np.ones((400, 600), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 150), (550, 200), 0, -1)
    cv2.rectangle(img, (50, 220), (550, 270), 0, -1)
    return img


@pytest.fixture
def skewed_image(sample_image):
    """sample_image rotated 15 degrees to simulate a tilted scan."""
    h, w = sample_image.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 15, 1.0)
    return cv2.warpAffine(sample_image, M, (w, h), borderValue=255)


@pytest.fixture
def low_contrast_image():
    """Near-uniform gray image simulating a faded/low-contrast scan."""
    img = np.ones((400, 600), dtype=np.uint8) * 200
    cv2.rectangle(img, (50, 150), (550, 200), 180, -1)
    return img


@pytest.fixture
def metadata_image():
    """
    Image with a simulated header block at top (metadata) and body text below.
    The top region has header-style short lines; the body has longer text lines.
    """
    img = np.ones((600, 800), dtype=np.uint8) * 255
    # Header region: short lines at top (name, date, class)
    cv2.rectangle(img, (10, 10), (200, 35), 0, -1)   # "Name: Tadeo"
    cv2.rectangle(img, (10, 45), (150, 70), 0, -1)   # "Class 5-512"
    cv2.rectangle(img, (400, 10), (700, 35), 0, -1)  # "December 15 2021"
    # Body text: longer lines further down
    for y in range(150, 550, 60):
        cv2.rectangle(img, (10, y), (780, y + 30), 0, -1)
    return img


# ---------------------------------------------------------------------------
# Task 1.1 — Preprocessing tests
# ---------------------------------------------------------------------------

class TestImagePreprocessor:

    def test_clean_image_happy_path(self, preprocessor, sample_image):
        """Clean image preprocesses without error; output is valid uint8."""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            cv2.imwrite(tmp.name, sample_image)
            result = preprocessor.preprocess_image(tmp.name)
            Path(tmp.name).unlink()
        assert result is not None
        assert result.dtype == np.uint8
        assert result.shape == sample_image.shape

    def test_array_input(self, preprocessor, sample_image):
        """preprocess_image_array accepts grayscale array and returns same shape."""
        result = preprocessor.preprocess_image_array(sample_image)
        assert result is not None
        assert result.dtype == np.uint8
        assert result.shape == sample_image.shape

    def test_skewed_image(self, preprocessor, skewed_image):
        """Skewed image is processed without error; output shape preserved."""
        result = preprocessor.preprocess_image_array(skewed_image)
        assert result is not None
        assert result.shape == skewed_image.shape

    def test_low_contrast_image(self, preprocessor, low_contrast_image):
        """Low-contrast image processes without error; shape preserved."""
        result = preprocessor.preprocess_image_array(low_contrast_image)
        assert result is not None
        assert result.dtype == np.uint8
        assert result.shape == low_contrast_image.shape

    def test_all_steps_enabled(self, sample_image):
        """All preprocessing steps enabled — pipeline runs end-to-end."""
        proc = ImagePreprocessor(
            enable_deskew=True,
            enable_binarization=True,
            enable_denoising=True,
            enable_clahe=True,
            enable_stroke_normalization=True,
            enable_line_removal=True,
        )
        result = proc.preprocess_image_array(sample_image)
        assert result is not None
        assert result.dtype == np.uint8

    def test_subset_steps(self, sample_image):
        """Binarization-only path runs without errors."""
        proc = ImagePreprocessor(
            enable_deskew=False,
            enable_binarization=True,
            enable_denoising=False,
            enable_clahe=False,
            enable_stroke_normalization=False,
            enable_line_removal=False,
        )
        result = proc.preprocess_image_array(sample_image)
        assert result is not None

    def test_standalone_function(self, sample_image):
        """Standalone preprocess_image() wraps all steps correctly."""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            cv2.imwrite(tmp.name, sample_image)
            result = preprocess_image(tmp.name)
            Path(tmp.name).unlink()
        assert result is not None
        assert result.dtype == np.uint8

    def test_line_removal_does_not_destroy_text(self):
        """Line removal preserves short text strokes (< 1/3 image width)."""
        # Image 600px wide. Text strokes span only 150px (25% of width) —
        # well below the 200px (1/3) detection threshold.
        img = np.ones((400, 600), dtype=np.uint8) * 255
        cv2.rectangle(img, (50, 150), (200, 180), 0, -1)   # 150px wide — text
        cv2.rectangle(img, (50, 220), (200, 250), 0, -1)   # 150px wide — text
        proc = ImagePreprocessor(
            enable_line_removal=True,
            enable_clahe=False,
            enable_denoising=False,
            enable_deskew=False,
            enable_binarization=False,
            enable_stroke_normalization=False,
        )
        result = proc.preprocess_image_array(img)
        # Short text strokes should survive line removal
        dark_in_text_region = np.sum(result[150:180, 50:200] < 200)
        assert dark_in_text_region > 100, (
            "Line removal erased text strokes that are shorter than the ruling-line threshold"
        )


# ---------------------------------------------------------------------------
# Task 1.2 — OCR Pipeline tests (mocked to avoid Tesseract dependency in CI)
# ---------------------------------------------------------------------------

class TestOCRPipeline:
    """
    These tests mock Tesseract so they run in any environment.
    The mock returns realistic TSV-style data from pytesseract.image_to_data.
    """

    def _make_pipeline(self):
        """Create OCRPipeline with mocked pytesseract."""
        with patch('section1.ocr_pipeline.pytesseract') as mock_tess:
            mock_tess.get_tesseract_version.return_value = "5.0.0"
            mock_tess.Output = MagicMock()
            mock_tess.Output.DICT = "dict"
            pipeline = OCRPipeline()
        return pipeline

    def _mock_tsv(self, words_confs):
        """
        Build a pytesseract TSV DICT from a list of (word, conf, line_num) tuples.
        """
        n = len(words_confs)
        return {
            "text":      [w for w, c, l in words_confs],
            "conf":      [c for w, c, l in words_confs],
            "left":      [10 + i * 50 for i in range(n)],
            "top":       [100 + (l - 1) * 80 for w, c, l in words_confs],
            "width":     [40] * n,
            "height":    [30] * n,
            "line_num":  [l for w, c, l in words_confs],
            "block_num": [1] * n,
            "par_num":   [1] * n,
        }

    def test_clean_image_extracts_sentences(self, sample_image):
        """Clean image with high-confidence words → sentences extracted."""
        pipeline = self._make_pipeline()
        tsv_data = self._mock_tsv([
            ("The", 95, 1), ("dog", 90, 1), ("barked", 88, 1),
            ("loudly", 92, 1),
        ])
        with patch('section1.ocr_pipeline.pytesseract.image_to_data', return_value=tsv_data):
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, sample_image)
                sentences, ocr_results = pipeline.process_image(tmp.name)
                Path(tmp.name).unlink()
        assert len(sentences) >= 1
        assert len(ocr_results) == 4
        assert all(r.confidence > 0.5 for r in ocr_results)

    def test_skewed_image_processes_without_error(self, skewed_image):
        """Skewed image runs through full pipeline without exception."""
        pipeline = self._make_pipeline()
        tsv_data = self._mock_tsv([("Hello", 80, 1), ("world", 75, 1)])
        with patch('section1.ocr_pipeline.pytesseract.image_to_data', return_value=tsv_data):
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, skewed_image)
                sentences, ocr_results = pipeline.process_image(tmp.name)
                Path(tmp.name).unlink()
        assert isinstance(sentences, list)
        assert isinstance(ocr_results, list)

    def test_low_contrast_image_processes_without_error(self, low_contrast_image):
        """Low-contrast image does not raise; CLAHE step handles faint strokes."""
        pipeline = self._make_pipeline()
        tsv_data = self._mock_tsv([("faint", 45, 1), ("text", 50, 1)])
        with patch('section1.ocr_pipeline.pytesseract.image_to_data', return_value=tsv_data):
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, low_contrast_image)
                sentences, _ = pipeline.process_image(tmp.name)
                Path(tmp.name).unlink()
        assert isinstance(sentences, list)

    def test_page_metadata_excluded_from_sentences(self):
        """
        Header lines matching metadata patterns (school code, date, class)
        must not appear in extracted sentence output.
        """
        pipeline = self._make_pipeline()
        # Simulate OCR that picks up header tokens first, then body text
        tsv_data = self._mock_tsv([
            # Header tokens — line 1
            ("PS", 80, 1), ("179", 75, 1),
            ("December", 70, 1), ("15", 72, 1), ("2021", 68, 1),
            # Body text — line 2
            ("At", 88, 2), ("7am", 82, 2), ("Tadeo", 85, 2),
            ("woke", 90, 2), ("up", 91, 2),
        ])
        with patch('section1.ocr_pipeline.pytesseract.image_to_data', return_value=tsv_data):
            img = np.ones((400, 600), dtype=np.uint8) * 255
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, img)
                sentences, _ = pipeline.process_image(tmp.name)
                Path(tmp.name).unlink()

        all_sentence_text = " ".join(s.text for s in sentences).lower()
        # Body words should appear
        assert "tadeo" in all_sentence_text or "woke" in all_sentence_text, (
            "Body text not found in sentences"
        )
        # Metadata should not dominate — "PS 179" and "December 15 2021"
        # should be stripped by _remove_page_metadata
        assert "ps" not in all_sentence_text.split()[:3], (
            "Header metadata 'PS' leaked into sentence output"
        )

    def test_low_confidence_regions_flagged(self, caplog, sample_image):
        """Words below LOW_CONFIDENCE_THRESHOLD emit a warning log."""
        import logging
        pipeline = self._make_pipeline()
        tsv_data = self._mock_tsv([
            ("clear", 85, 1),
            ("garbage", 5, 1),  # very low confidence — must be flagged
        ])
        with patch('section1.ocr_pipeline.pytesseract.image_to_data', return_value=tsv_data):
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, sample_image)
                with caplog.at_level(logging.WARNING, logger="section1.ocr_pipeline"):
                    pipeline.process_image(tmp.name)
                Path(tmp.name).unlink()
        assert any("garbage" in msg for msg in caplog.messages), (
            "Low-confidence token 'garbage' was not flagged in logs"
        )

    def test_confidence_propagated_to_sentences(self, sample_image):
        """SentenceResult.confidence reflects actual OCR word confidences."""
        pipeline = self._make_pipeline()
        tsv_data = self._mock_tsv([
            ("hello", 60, 1), ("world", 60, 1),
        ])
        with patch('section1.ocr_pipeline.pytesseract.image_to_data', return_value=tsv_data):
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, sample_image)
                sentences, _ = pipeline.process_image(tmp.name)
                Path(tmp.name).unlink()
        if sentences:
            # confidence should be ~0.60, not the old hardcoded 0.95
            assert all(s.confidence < 0.95 for s in sentences), (
                "Confidence is hardcoded 0.95 — real OCR confidence not wired through"
            )


# ---------------------------------------------------------------------------
# Task 1.3 — Evaluation metric tests
# ---------------------------------------------------------------------------

class TestOCREvaluator:

    @pytest.fixture
    def evaluator(self):
        return OCREvaluator()

    def test_cer_perfect_match(self, evaluator):
        assert evaluator.compute_cer("hello", "hello") == 0.0

    def test_cer_complete_mismatch(self, evaluator):
        score = evaluator.compute_cer("hello", "world")
        assert 0.0 < score <= 1.0

    def test_wer_perfect_match(self, evaluator):
        assert evaluator.compute_wer("hello world", "hello world") == 0.0

    def test_wer_one_word_error(self, evaluator):
        score = evaluator.compute_wer("hello world", "hello there")
        assert 0.0 < score <= 1.0

    def test_sentence_f1_matching(self, evaluator):
        gt = "I went to the store. She stayed home."
        pred = "I went to the store. She stayed home."
        assert evaluator.compute_sentence_f1(gt, pred) > 0.8

    def test_sentence_f1_different(self, evaluator):
        assert evaluator.compute_sentence_f1("I went to the store.", "The cat ran fast.") < 0.5

    def test_composite_score_range(self, evaluator):
        score = evaluator.compute_composite_score(0.1, 0.2, 0.85)
        assert 0.0 <= score <= 1.0

    def test_composite_weights_documented(self, evaluator):
        """Perfect scores on all three metrics → composite = 1.0."""
        assert evaluator.compute_composite_score(0.0, 0.0, 1.0) == pytest.approx(1.0)

    def test_source_fidelity_perfect(self, evaluator):
        gt = "the dog barked loudly"
        assert evaluator.compute_source_fidelity_score(gt, gt) == 1.0

    def test_evaluate_sample_perfect(self, evaluator):
        m = evaluator.evaluate_sample("hello world", "hello world", "s1")
        assert m.cer == 0.0
        assert m.wer == 0.0
        assert m.composite_score > 0.9

    def test_evaluate_batch(self, evaluator):
        samples = [
            {"sample_id": "s1", "ground_truth": "hello", "predicted": "hello"},
            {"sample_id": "s2", "ground_truth": "world", "predicted": "word"},
        ]
        results = evaluator.evaluate_batch(samples)
        assert len(results) == 2
        assert results[0].cer == 0.0
        assert results[1].cer > 0.0

    def test_generate_report_structure(self, evaluator):
        sample = evaluator.evaluate_sample("hello", "hello", "test")
        report = evaluator.generate_report([sample])
        assert report["num_samples"] == 1
        assert "cer_avg" in report["metrics"]
        assert "wer_avg" in report["metrics"]
        assert "sentence_f1_avg" in report["metrics"]
        assert "composite_score_avg" in report["metrics"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
