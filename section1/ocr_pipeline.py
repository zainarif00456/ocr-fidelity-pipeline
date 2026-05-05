"""OCR pipeline for handwritten text extraction."""

import numpy as np
import cv2
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Tuple, Union, Optional
import logging

import pytesseract
import spacy

from section1.preprocessing import ImagePreprocessor
from utils.types import OCRResult, SentenceResult

logger = logging.getLogger(__name__)

# Tesseract config for handwritten documents:
#   --psm 6   : assume uniform block of text (best for full handwritten pages)
#   --oem 1   : LSTM neural net only (more accurate than combined legacy+LSTM)
TESS_CONFIG = "--psm 6 --oem 1"

# Words with confidence below this are flagged as low-confidence
LOW_CONFIDENCE_THRESHOLD = 40  # Tesseract reports 0–100

# Header metadata patterns — matched against individual tokens
_HEADER_PATTERNS = [
    r"^(page|name|date|title|subject|re:|class|school)\b",
    r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$",   # date like 12/15/2021
    r"^(january|february|march|april|may|june|july|august|"
    r"september|october|november|december)$",
    r"^ps\s*\d+$",       # "PS179" as single token
    r"^ps$",             # "PS" when followed by number as separate token
    r"^class\b",         # "Class", "class 5-512"
    r"^\d{4}$",          # standalone year like 2021 in header
]


class OCRPipeline:
    """
    End-to-end OCR pipeline: preprocess → Tesseract → sentence segmentation.

    Engine choice — Tesseract 5 (LSTM, PSM 6):
    Tesseract 5's LSTM engine handles irregular handwriting geometry better
    than EasyOCR's CRNN recognizer, which is optimised for printed/scene text.
    Tesseract returns per-word confidence scores natively via TSV output,
    satisfying the low-confidence flagging requirement. PSM 6 treats the page
    as a single uniform text block, which matches full-page handwritten documents.
    EasyOCR was evaluated and produced near-zero confidence on this cursive style;
    Tesseract recovered significantly more real words.
    """

    def __init__(self,
                 languages: str = "eng",
                 preprocessor: Optional[ImagePreprocessor] = None,
                 tesseract_config: str = TESS_CONFIG):
        self.languages = languages
        self.tesseract_config = tesseract_config
        self.preprocessor = preprocessor or ImagePreprocessor()

        # Verify Tesseract is available
        try:
            pytesseract.get_tesseract_version()
            logger.info("Tesseract available: %s", pytesseract.get_tesseract_version())
        except pytesseract.TesseractNotFoundError:
            raise RuntimeError(
                "Tesseract not found. Install with: sudo apt install tesseract-ocr"
            )

        logger.info("Loading spaCy model for sentence segmentation")
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("Downloading spaCy model...")
            import subprocess as sp
            sp.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
            self.nlp = spacy.load("en_core_web_sm")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _tesseract_tsv(self, image: np.ndarray) -> List[Dict]:
        """
        Run Tesseract on a preprocessed image and return per-word TSV data.

        Returns list of dicts with keys: text, conf, left, top, width, height.
        Words with conf == -1 (block/line separators) are excluded.
        """
        data = pytesseract.image_to_data(
            image,
            lang=self.languages,
            config=self.tesseract_config,
            output_type=pytesseract.Output.DICT,
        )

        words = []
        n = len(data["text"])
        for i in range(n):
            text = data["text"][i].strip()
            conf = float(data["conf"][i])
            if not text or conf < 0:
                continue
            words.append({
                "text": text,
                "conf": conf,
                "left": data["left"][i],
                "top": data["top"][i],
                "width": data["width"][i],
                "height": data["height"][i],
                "line_num": data["line_num"][i],
                "block_num": data["block_num"][i],
                "par_num": data["par_num"][i],
            })
        return words

    def _reconstruct_lines(self, words: List[Dict]) -> List[str]:
        """
        Reconstruct reading-order lines from Tesseract word-level TSV output.

        Groups words by (block_num, par_num, line_num) which Tesseract assigns,
        then sorts groups by vertical position for correct reading order.
        """
        from collections import defaultdict
        line_groups: Dict[Tuple, List[Dict]] = defaultdict(list)
        for w in words:
            key = (w["block_num"], w["par_num"], w["line_num"])
            line_groups[key].append(w)

        # Sort lines by top-y of first word in each line
        def line_top(group):
            return min(w["top"] for w in group)

        sorted_lines = sorted(line_groups.values(), key=line_top)

        lines = []
        for group in sorted_lines:
            # Sort words left-to-right within line
            group_sorted = sorted(group, key=lambda w: w["left"])
            line_text = " ".join(w["text"] for w in group_sorted)
            lines.append(line_text)

        return lines

    def _remove_page_metadata(self, lines: List[str]) -> List[str]:
        """
        Strip header metadata lines (name, date, school, title).

        Checks the first 4 non-empty lines. A line is treated as a header if:
        - It is short (< 80 chars), AND
        - At least one token in the line matches a header pattern, OR
          the whole line matches a header pattern.

        Stops stripping as soon as a non-header line is encountered —
        header lines are always at the top of the page.
        """
        result = []
        header_done = False
        checked = 0

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            if not header_done and checked < 4:
                tokens = stripped.split()
                # A line is a header if any individual token or the full line matches
                line_is_header = len(stripped) < 80 and (
                    any(re.search(p, stripped, re.IGNORECASE) for p in _HEADER_PATTERNS)
                    or any(
                        re.search(p, tok, re.IGNORECASE)
                        for tok in tokens
                        for p in _HEADER_PATTERNS
                    )
                )
                checked += 1
                if line_is_header:
                    logger.debug("Skipping header line: %r", stripped)
                    continue
                else:
                    header_done = True

            result.append(stripped)

        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_text_from_image(
        self,
        image_path: Union[str, Path],
        confidence_threshold: float = 0.0,
    ) -> Tuple[str, List[OCRResult]]:
        """
        Load, preprocess, and OCR an image.

        Args:
            image_path: Path to image file (any format OpenCV supports)
            confidence_threshold: 0–100; words below this are still included
                                  but flagged via logger.warning

        Returns:
            (full_text, ocr_results) where full_text is the page text joined
            by newlines per Tesseract line, and ocr_results has per-word data.
        """
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        preprocessed = self.preprocessor.preprocess_image_array(image)

        logger.debug("Running Tesseract OCR on: %s", image_path)
        words = self._tesseract_tsv(preprocessed)

        ocr_results = []
        for w in words:
            conf_norm = w["conf"] / 100.0  # normalise to 0–1 for OCRResult
            is_low = w["conf"] < LOW_CONFIDENCE_THRESHOLD
            if is_low:
                logger.warning(
                    "Low confidence (%.0f) region: %r", w["conf"], w["text"]
                )
            if w["conf"] >= confidence_threshold * 100:
                bbox = [
                    [w["left"], w["top"]],
                    [w["left"] + w["width"], w["top"]],
                    [w["left"] + w["width"], w["top"] + w["height"]],
                    [w["left"], w["top"] + w["height"]],
                ]
                ocr_results.append(OCRResult(
                    text=w["text"],
                    confidence=conf_norm,
                    bounding_box=bbox,
                ))

        # Reconstruct reading-order lines then join
        lines = self._reconstruct_lines(words)
        full_text = "\n".join(lines)
        return full_text, ocr_results

    def segment_into_sentences(
        self,
        text: str,
        ocr_results: List[OCRResult],
    ) -> List[SentenceResult]:
        """
        Segment page text into sentences using spaCy rule-based sentencizer.

        Strips header metadata first. Propagates real per-sentence average
        confidence derived from OCR word confidences.
        """
        # Split into lines, strip metadata, rejoin as paragraph
        lines = text.split("\n")
        body_lines = self._remove_page_metadata(lines)
        cleaned = " ".join(body_lines).strip()

        if not cleaned:
            return []

        # Build word→confidence lookup (lowercase key, last-seen wins)
        word_conf: Dict[str, float] = {}
        for r in ocr_results:
            word_conf[r.text.lower()] = r.confidence

        doc = self.nlp(cleaned)
        results = []
        for sent in doc.sents:
            sent_text = sent.text.strip()
            if not sent_text:
                continue

            # Average confidence of words in this sentence
            word_confs = [
                word_conf.get(tok.text.lower(), 0.5)
                for tok in sent
                if not tok.is_space
            ]
            avg_conf = float(np.mean(word_confs)) if word_confs else 0.5

            results.append(SentenceResult(
                text=sent_text,
                source_sentences=len(ocr_results),
                confidence=avg_conf,
            ))

        return results

    def process_image(
        self,
        image_path: Union[str, Path],
        confidence_threshold: float = 0.0,
    ) -> Tuple[List[SentenceResult], List[OCRResult]]:
        """Full pipeline: preprocess → OCR → segment sentences."""
        full_text, ocr_results = self.extract_text_from_image(
            image_path, confidence_threshold
        )
        sentences = self.segment_into_sentences(full_text, ocr_results)
        logger.info("Extracted %d sentences from %s", len(sentences), image_path)
        return sentences, ocr_results


def process_image_simple(
    image_path: Union[str, Path],
) -> Tuple[List[str], List[Dict]]:
    """Standalone convenience wrapper."""
    pipeline = OCRPipeline()
    sentences_objs, ocr_results = pipeline.process_image(image_path)
    return (
        [s.text for s in sentences_objs],
        [{"text": r.text, "confidence": r.confidence, "bounding_box": r.bounding_box}
         for r in ocr_results],
    )
