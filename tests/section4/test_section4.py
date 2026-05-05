"""Tests for Section 4: SFS metric and Hybrid OCR pipeline."""

import numpy as np
import pytest
import cv2
from unittest.mock import MagicMock

from section4.sfs import sfs, sfs_detail, _tokenise


# ---------------------------------------------------------------------------
# Task 4.1 — SFS metric
# ---------------------------------------------------------------------------

class TestSFS:

    def test_perfect_fidelity(self):
        """Identical strings → SFS = 1.0."""
        assert sfs("she wuz tired", "she wuz tired") == 1.0

    def test_all_corrected(self):
        """All non-standard tokens replaced by standard words → SFS = 0.0."""
        # "wuz" → "was": non-standard → standard (silent correction)
        score = sfs("she wuz tired", "she was tired")
        assert score == 0.0

    def test_ocr_noise_not_penalised(self):
        """Non-standard → different non-standard (OCR noise) → SFS = 1.0."""
        # "wuz" → "wuz✗" stays out of dictionary — not a silent correction
        score = sfs("she wuz tired", "she wuz✗ tired")
        assert score == 1.0

    def test_partial_correction(self):
        """One of two non-standard tokens corrected → SFS = 0.5."""
        # "becaus" → "because" (correction), "wuz" → "wuz" (preserved)
        score = sfs("becaus I wuz tired", "because I wuz tired")
        assert score == pytest.approx(0.5, abs=0.01)

    def test_empty_ground_truth(self):
        assert sfs("", "anything") == 1.0

    def test_no_nonstandard_tokens(self):
        """All GT tokens are standard words → nothing to preserve → SFS = 1.0."""
        assert sfs("the dog barked", "the cat barked") == 1.0

    def test_standard_to_nonstandard_not_penalised(self):
        """OCR turns standard word into non-standard → not a silent correction."""
        # "said" → "siad": standard → non-standard (misread, not normalisation)
        score = sfs("she said hello", "she siad hello")
        assert score == 1.0

    def test_worked_example_1_pred_a(self):
        """Example 1 Pred A: both non-std tokens silently corrected → SFS = 0.0."""
        gt = "becaus I wuz tired I went home"
        pred = "because I was tired I went home"
        assert sfs(gt, pred) == 0.0

    def test_worked_example_1_pred_b(self):
        """Example 1 Pred B: OCR noise on one token, other preserved → SFS = 1.0."""
        gt = "becaus I wuz tired I went home"
        pred = "becuse I wuz tired I went home"
        # "becuse" is also non-standard → not a silent correction
        assert sfs(gt, pred) == 1.0

    def test_worked_example_2_silent_correction(self):
        """Example 2: 'siad' → 'said' is a silent correction → SFS = 0.0."""
        assert sfs("she siad hello", "she said hello") == 0.0

    def test_worked_example_2_verbatim(self):
        """Example 2: verbatim prediction → SFS = 1.0."""
        assert sfs("she siad hello", "she siad hello") == 1.0

    def test_predicted_shorter_than_gt(self):
        """Prediction shorter than GT — missing tokens not counted as corrections."""
        # "wuz" has no corresponding prediction token → not a correction
        score = sfs("becaus wuz", "because")
        # "becaus" → "because" is a correction, "wuz" missing = not correction
        assert score == pytest.approx(0.5, abs=0.01)

    def test_sfs_detail_structure(self):
        """sfs_detail returns expected keys."""
        detail = sfs_detail("becaus I wuz", "because I was")
        assert "sfs" in detail
        assert "non_standard_count" in detail
        assert "silent_corrections" in detail
        assert "silent_correction_count" in detail
        assert detail["silent_correction_count"] == 2
        assert detail["sfs"] == 0.0

    def test_sfs_detail_no_corrections(self):
        detail = sfs_detail("the dog ran", "the cat ran")
        assert detail["non_standard_count"] == 0
        assert detail["silent_correction_count"] == 0
        assert detail["sfs"] == 1.0

    def test_score_range(self):
        """SFS always in [0.0, 1.0]."""
        pairs = [
            ("wuz becaus siad", "was because said"),
            ("", ""),
            ("normal words here", "normal words here"),
            ("abc def", "xyz uvw"),
        ]
        for gt, pred in pairs:
            score = sfs(gt, pred)
            assert 0.0 <= score <= 1.0, f"Out of range for ({gt!r}, {pred!r}): {score}"

    def test_tokeniser_strips_punctuation(self):
        tokens = _tokenise("Hello, world! It's fine.")
        assert "hello" in tokens
        assert "world" in tokens

    def test_edge_case_misleading_result(self):
        """
        'scred' → 'scared': OCR inserts 'a', lands on a real dictionary word.
        SFS = 0.0 even though this was a genuine misread, not intentional normalisation.
        Documents the known limitation: SFS cannot distinguish accidental
        dictionary hits from intentional silent corrections.
        """
        score = sfs("she was scred of the dark", "she was scared of the dark")
        # 'scared' IS in the dictionary → SFS penalises as silent correction
        assert score == 0.0  # confirms the limitation exists


# ---------------------------------------------------------------------------
# Task 4.2 — Hybrid OCR pipeline (unit tests, no real image/LLM required)
# ---------------------------------------------------------------------------

class TestHybridOCRComponents:

    def test_find_low_confidence_regions_basic(self):
        from section4.hybrid_ocr import _find_low_confidence_regions, WordToken
        tokens = [
            WordToken("hello", 0.9, 0, 0, 50, 20),   # high conf
            WordToken("wuz",   0.2, 60, 0, 40, 20),  # low conf
            WordToken("tired", 0.1, 110, 0, 50, 20), # low conf
            WordToken("today", 0.85, 170, 0, 50, 20),# high conf
        ]
        regions = _find_low_confidence_regions(tokens, threshold=40)
        assert len(regions) == 1
        assert regions[0] == [1, 2]

    def test_find_low_confidence_regions_none(self):
        from section4.hybrid_ocr import _find_low_confidence_regions, WordToken
        tokens = [
            WordToken("hello", 0.9, 0, 0, 50, 20),
            WordToken("world", 0.8, 60, 0, 50, 20),
        ]
        assert _find_low_confidence_regions(tokens, threshold=40) == []

    def test_region_bounding_box(self):
        from section4.hybrid_ocr import _region_bounding_box, WordToken
        tokens = [
            WordToken("a", 0.5, 10, 20, 30, 15),
            WordToken("b", 0.3, 50, 25, 40, 15),
        ]
        x, y, w, h = _region_bounding_box(tokens, [0, 1], padding=0)
        assert x == 10
        assert y == 20
        assert w == 80   # 50+40 - 10
        assert h == 20   # max(20+15, 25+15) - 20

    def test_sfs_guardrail_passes(self):
        from section4.hybrid_ocr import _sfs_guardrail_passes
        # LLM preserves non-standard form → SFS = 1.0 → passes
        passes, score = _sfs_guardrail_passes("wuz tired", "wuz tired", guardrail=0.8)
        assert passes is True
        assert score == 1.0

    def test_sfs_guardrail_fails(self):
        from section4.hybrid_ocr import _sfs_guardrail_passes
        # LLM corrects non-standard form → SFS = 0.0 → fails
        passes, score = _sfs_guardrail_passes("wuz tired", "was tired", guardrail=0.8)
        assert passes is False
        assert score == 0.0

    def test_length_guard_passes(self):
        from section4.hybrid_ocr import _length_guard_passes
        assert _length_guard_passes("hello world", "hello world") is True
        assert _length_guard_passes("hello world", "hello") is False
        assert _length_guard_passes("one", "one two") is False

    def test_hybrid_pipeline_tesseract_only(self, tmp_path):
        """Tesseract-only mode (no LLM) runs without error on a blank image."""
        from section4.hybrid_ocr import HybridOCRPipeline
        from unittest.mock import patch, MagicMock

        # Blank white image
        img = np.ones((200, 400), dtype=np.uint8) * 255
        img_path = tmp_path / "test.png"
        cv2.imwrite(str(img_path), img)

        with patch("section1.ocr_pipeline.pytesseract") as mock_tess:
            mock_tess.get_tesseract_version.return_value = "5.0.0"
            mock_tess.Output = MagicMock()
            mock_tess.Output.DICT = "dict"
            mock_tess.image_to_data.return_value = {
                "text": ["hello", "world"],
                "conf": [85, 90],
                "left": [10, 70], "top": [10, 10],
                "width": [50, 50], "height": [20, 20],
                "line_num": [1, 1], "block_num": [1, 1], "par_num": [1, 1],
            }
            pipeline = HybridOCRPipeline(llm_transcriber=None)
            result = pipeline.process_image(img_path, use_llm=False)

        assert result.low_conf_regions == 0
        assert result.llm_accepted == 0
        assert "hello" in result.full_text or result.full_text == ""

    def test_hybrid_pipeline_llm_accepted(self, tmp_path):
        """LLM output accepted when SFS guardrail and length guard both pass."""
        from section4.hybrid_ocr import HybridOCRPipeline, LLMTranscriber

        class FakeTranscriber(LLMTranscriber):
            def transcribe_region(self, crop, context=""):
                return "wuz"  # preserves non-standard form → SFS = 1.0

        img = np.ones((200, 400), dtype=np.uint8) * 255
        img_path = tmp_path / "test.png"
        cv2.imwrite(str(img_path), img)

        with patch("section1.ocr_pipeline.pytesseract") as mock_tess:
            mock_tess.get_tesseract_version.return_value = "5.0.0"
            mock_tess.Output = MagicMock()
            mock_tess.Output.DICT = "dict"
            # One low-confidence word "wuz" at conf=20
            mock_tess.image_to_data.return_value = {
                "text": ["she", "wuz", "tired"],
                "conf": [88, 20, 85],
                "left": [0, 60, 110], "top": [10, 10, 10],
                "width": [50, 40, 50], "height": [20, 20, 20],
                "line_num": [1, 1, 1], "block_num": [1, 1, 1], "par_num": [1, 1, 1],
            }
            pipeline = HybridOCRPipeline(
                llm_transcriber=FakeTranscriber(),
                confidence_threshold=40,
            )
            result = pipeline.process_image(img_path, use_llm=True)

        assert result.low_conf_regions == 1
        assert result.llm_accepted == 1
        assert result.llm_rejected == 0

    def test_hybrid_pipeline_llm_rejected_by_sfs(self, tmp_path):
        """LLM silently corrects non-standard form → guardrail rejects it."""
        from section4.hybrid_ocr import HybridOCRPipeline, LLMTranscriber

        class SilentCorrector(LLMTranscriber):
            def transcribe_region(self, crop, context=""):
                return "was"  # "wuz" → "was": silent correction → SFS = 0.0

        img = np.ones((200, 400), dtype=np.uint8) * 255
        img_path = tmp_path / "test.png"
        cv2.imwrite(str(img_path), img)

        with patch("section1.ocr_pipeline.pytesseract") as mock_tess:
            mock_tess.get_tesseract_version.return_value = "5.0.0"
            mock_tess.Output = MagicMock()
            mock_tess.Output.DICT = "dict"
            mock_tess.image_to_data.return_value = {
                "text": ["wuz"],
                "conf": [15],
                "left": [0], "top": [10],
                "width": [40], "height": [20],
                "line_num": [1], "block_num": [1], "par_num": [1],
            }
            pipeline = HybridOCRPipeline(
                llm_transcriber=SilentCorrector(),
                confidence_threshold=40,
                sfs_guardrail=0.8,
            )
            result = pipeline.process_image(img_path, use_llm=True)

        assert result.llm_rejected == 1
        assert result.llm_accepted == 0
        # Original Tesseract word kept (flagged)
        assert any(t.source == "tesseract_flagged" for t in result.word_tokens)


from unittest.mock import patch

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
