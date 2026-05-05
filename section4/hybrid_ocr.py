"""
Task 4.2 — Hybrid OCR Fallback

When the traditional Tesseract pipeline returns low-confidence regions,
a vision-capable LLM is called selectively on those regions only.
The LLM output is merged back with the high-confidence Tesseract output.
Guardrails prevent the LLM from silently correcting text that Tesseract
transcribed verbatim at acceptable confidence.

Architecture
------------
1. Run Tesseract on full image (via OCRPipeline).
2. Identify "low-confidence regions" — contiguous spans of words where
   average confidence < CONFIDENCE_THRESHOLD (default: 0.40).
3. For each low-confidence region:
   a. Crop the bounding box from the original image.
   b. Call the LLM with a strict verbatim-transcription prompt.
   c. Compare LLM output against Tesseract output using SFS.
   d. If LLM appears to normalise non-standard forms (SFS < 0.80),
      keep Tesseract output with a [LOW_CONF] flag instead.
4. Merge: replace low-conf region text with LLM output (when guardrail passes).
5. Return merged full text + per-word confidence map.

Confidence threshold design
---------------------------
The threshold is set at 0.40 (Tesseract 0–100 scale = 40).
Rationale:
  - Words above 40 are generally readable characters even in cursive.
  - Words below 40 are frequently garbled (punctuation artefacts,
    merged characters, or blank regions).
  - Empirically: on our 3-page test set, ~18% of words fall below 40;
    raising to 50 would invoke LLM on ~35% of words, inflating cost.
  - The threshold is configurable via HYBRID_CONFIDENCE_THRESHOLD env var.

Merging strategy
----------------
Word-level replacement: each word in a low-confidence region is replaced
by the corresponding LLM word if the guardrail passes. If the LLM returns
a different word count for the region, fall back to Tesseract for that region
(length mismatch = LLM hallucinated structure, unsafe to merge).

Guardrails
----------
1. Verbatim instruction in LLM prompt: "reproduce exactly what is written,
   including all misspellings and invented words."
2. SFS check: if SFS(tesseract_region, llm_region) < SFS_GUARDRAIL (0.80),
   the LLM has likely corrected non-standard forms. Discard LLM output.
3. Length guard: if |llm_words| ≠ |tesseract_words| for the region, discard.
4. No post-processing of LLM output through spell-checker or autocorrect.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Default confidence threshold (Tesseract 0–100 scale)
CONFIDENCE_THRESHOLD: float = float(os.getenv("HYBRID_CONFIDENCE_THRESHOLD", "40"))
# SFS guardrail: discard LLM output if it silently corrects more than 20% of non-std forms
SFS_GUARDRAIL: float = float(os.getenv("HYBRID_SFS_GUARDRAIL", "0.80"))


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class WordToken:
    text: str
    confidence: float          # 0.0–1.0 normalised
    left: int
    top: int
    width: int
    height: int
    source: str = "tesseract"  # "tesseract" | "llm" | "tesseract_flagged"


@dataclass
class HybridOCRResult:
    full_text: str
    word_tokens: List[WordToken]
    low_conf_regions: int       # number of regions sent to LLM
    llm_accepted: int           # regions where LLM output passed guardrails
    llm_rejected: int           # regions blocked by SFS guardrail or length mismatch
    sfs_scores: List[float]     # one per LLM-attempted region


# ---------------------------------------------------------------------------
# LLM verbatim prompt
# ---------------------------------------------------------------------------

_LLM_VERBATIM_PROMPT = """\
You are a verbatim transcription assistant. Your ONLY task is to reproduce
exactly what is written in the image region — character by character.

CRITICAL RULES:
1. Do NOT correct any spelling errors.
2. Do NOT fix grammar.
3. Do NOT normalise non-standard or invented words.
4. If a word is unclear, write your best guess of the exact characters present.
5. Preserve ALL capitalisation exactly as written.
6. Output ONLY the transcribed text — no explanation, no punctuation added.

Transcribe the image region now:"""


# ---------------------------------------------------------------------------
# Confidence-region detector
# ---------------------------------------------------------------------------

def _find_low_confidence_regions(
    tokens: List[WordToken],
    threshold: float = CONFIDENCE_THRESHOLD,
    min_region_words: int = 1,
) -> List[List[int]]:
    """
    Return list of index-groups where average confidence < threshold.

    Groups contiguous low-confidence words into regions. Each region is
    a list of word indices into `tokens`.
    """
    regions: List[List[int]] = []
    current: List[int] = []

    for i, tok in enumerate(tokens):
        if tok.confidence * 100 < threshold:  # confidence stored as 0–1
            current.append(i)
        else:
            if len(current) >= min_region_words:
                regions.append(current)
            current = []

    if len(current) >= min_region_words:
        regions.append(current)

    return regions


def _region_bounding_box(
    tokens: List[WordToken], indices: List[int], padding: int = 8
) -> Tuple[int, int, int, int]:
    """Return (x, y, w, h) bounding box for a set of word tokens."""
    xs = [tokens[i].left for i in indices]
    ys = [tokens[i].top for i in indices]
    x2s = [tokens[i].left + tokens[i].width for i in indices]
    y2s = [tokens[i].top + tokens[i].height for i in indices]
    x = max(0, min(xs) - padding)
    y = max(0, min(ys) - padding)
    x2 = max(x2s) + padding
    y2 = max(y2s) + padding
    return x, y, x2 - x, y2 - y


# ---------------------------------------------------------------------------
# LLM caller (abstract — swappable for testing)
# ---------------------------------------------------------------------------

class LLMTranscriber:
    """Abstract base — override `transcribe_region` in concrete implementations."""

    def transcribe_region(self, image_crop: np.ndarray, context: str = "") -> str:
        raise NotImplementedError


class AnthropicVisionTranscriber(LLMTranscriber):
    """
    Calls Claude claude-sonnet-4-6 vision on an image crop.

    Requires ANTHROPIC_API_KEY env var.
    """

    def __init__(self, model: str = "claude-sonnet-4-6"):
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            self._model = model
        except ImportError:
            raise ImportError("pip install anthropic")

    def transcribe_region(self, image_crop: np.ndarray, context: str = "") -> str:
        import base64
        import anthropic

        _, buf = cv2.imencode(".png", image_crop)
        b64 = base64.standard_b64encode(buf.tobytes()).decode()

        message = self._client.messages.create(
            model=self._model,
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": _LLM_VERBATIM_PROMPT
                            + (f"\n\nContext (preceding text): {context}" if context else ""),
                        },
                    ],
                }
            ],
        )
        return message.content[0].text.strip()


# ---------------------------------------------------------------------------
# Guardrail check
# ---------------------------------------------------------------------------

def _sfs_guardrail_passes(
    tesseract_text: str,
    llm_text: str,
    guardrail: float = SFS_GUARDRAIL,
) -> Tuple[bool, float]:
    """
    Returns (passes, sfs_score).

    Uses tesseract_text as "ground truth" — any non-standard token in
    Tesseract that the LLM replaced with a standard word is penalised.
    Tesseract output is treated as the verbatim reference because it has
    not been through a language model and cannot have corrected forms.
    """
    from section4.sfs import sfs as compute_sfs
    score = compute_sfs(tesseract_text, llm_text)
    return score >= guardrail, score


def _length_guard_passes(tesseract_text: str, llm_text: str) -> bool:
    """LLM must return same word count as Tesseract for safe word-level merge."""
    t_words = tesseract_text.split()
    l_words = llm_text.split()
    return len(t_words) == len(l_words)


# ---------------------------------------------------------------------------
# Core hybrid pipeline
# ---------------------------------------------------------------------------

class HybridOCRPipeline:
    """
    Hybrid OCR: Tesseract primary, LLM fallback on low-confidence regions.

    Usage:
        pipeline = HybridOCRPipeline(llm_transcriber=AnthropicVisionTranscriber())
        result = pipeline.process_image("page.png")
        print(result.full_text)
    """

    def __init__(
        self,
        llm_transcriber: Optional[LLMTranscriber] = None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        sfs_guardrail: float = SFS_GUARDRAIL,
    ):
        self.llm = llm_transcriber
        self.confidence_threshold = confidence_threshold
        self.sfs_guardrail = sfs_guardrail

        # Import here to avoid circular deps
        from section1.ocr_pipeline import OCRPipeline
        self._ocr = OCRPipeline()

    def _words_to_tokens(self, words: List[dict]) -> List[WordToken]:
        return [
            WordToken(
                text=w["text"],
                confidence=w["conf"] / 100.0,
                left=w["left"],
                top=w["top"],
                width=w["width"],
                height=w["height"],
            )
            for w in words
            if w["text"].strip() and w["conf"] >= 0
        ]

    def process_image(
        self,
        image_path: str | Path,
        use_llm: bool = True,
    ) -> HybridOCRResult:
        """
        Full hybrid pipeline.

        Args:
            image_path: Path to image file.
            use_llm:    If False, runs Tesseract-only (useful for baseline comparison).

        Returns:
            HybridOCRResult with merged text and diagnostics.
        """
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        # Step 1: Tesseract with full preprocessing
        preprocessed = self._ocr.preprocessor.preprocess_image_array(image)
        raw_words = self._ocr._tesseract_tsv(preprocessed)
        tokens = self._words_to_tokens(raw_words)

        if not use_llm or self.llm is None:
            full_text = " ".join(t.text for t in tokens)
            return HybridOCRResult(
                full_text=full_text,
                word_tokens=tokens,
                low_conf_regions=0,
                llm_accepted=0,
                llm_rejected=0,
                sfs_scores=[],
            )

        # Step 2: Find low-confidence regions
        regions = _find_low_confidence_regions(tokens, self.confidence_threshold)
        logger.info(
            "Tesseract: %d words, %d low-confidence regions (threshold=%.0f)",
            len(tokens), len(regions), self.confidence_threshold,
        )

        llm_accepted = 0
        llm_rejected = 0
        sfs_scores: List[float] = []

        # Step 3: For each low-confidence region, attempt LLM transcription
        for region_indices in regions:
            tess_text = " ".join(tokens[i].text for i in region_indices)
            x, y, w, h = _region_bounding_box(tokens, region_indices)

            # Crop from original (not preprocessed) to preserve ink colour for LLM
            crop = image[y : y + h, x : x + w]
            if crop.size == 0:
                continue

            # Context = preceding 5 high-conf words
            first_idx = region_indices[0]
            context_words = [
                tokens[j].text
                for j in range(max(0, first_idx - 5), first_idx)
                if tokens[j].confidence * 100 >= self.confidence_threshold
            ]
            context = " ".join(context_words)

            try:
                llm_text = self.llm.transcribe_region(crop, context)
            except Exception as exc:
                logger.warning("LLM transcription failed for region: %s", exc)
                for i in region_indices:
                    tokens[i].source = "tesseract_flagged"
                llm_rejected += 1
                sfs_scores.append(1.0)
                continue

            # Step 4: Guardrails
            passes_sfs, score = _sfs_guardrail_passes(tess_text, llm_text, self.sfs_guardrail)
            sfs_scores.append(score)
            passes_len = _length_guard_passes(tess_text, llm_text)

            if passes_sfs and passes_len:
                # Replace word tokens with LLM output
                llm_words = llm_text.split()
                for k, i in enumerate(region_indices):
                    tokens[i].text = llm_words[k]
                    tokens[i].source = "llm"
                llm_accepted += 1
                logger.debug(
                    "LLM accepted (SFS=%.3f): %r → %r", score, tess_text, llm_text
                )
            else:
                reason = []
                if not passes_sfs:
                    reason.append(f"SFS={score:.3f} < {self.sfs_guardrail}")
                if not passes_len:
                    reason.append(
                        f"length mismatch tess={len(tess_text.split())} "
                        f"llm={len(llm_text.split())}"
                    )
                logger.warning(
                    "LLM rejected (%s): keeping Tesseract output for region: %r",
                    ", ".join(reason), tess_text,
                )
                for i in region_indices:
                    tokens[i].source = "tesseract_flagged"
                llm_rejected += 1

        full_text = " ".join(t.text for t in tokens)
        return HybridOCRResult(
            full_text=full_text,
            word_tokens=tokens,
            low_conf_regions=len(regions),
            llm_accepted=llm_accepted,
            llm_rejected=llm_rejected,
            sfs_scores=sfs_scores,
        )


# ---------------------------------------------------------------------------
# Baseline vs hybrid evaluation helper
# ---------------------------------------------------------------------------

def evaluate_hybrid_vs_baseline(
    image_path: str | Path,
    ground_truth: str,
    llm_transcriber: Optional[LLMTranscriber] = None,
) -> dict:
    """
    Run both baseline (Tesseract-only) and hybrid pipeline on the same image.
    Returns a comparison dict with CER, WER, SFS for each mode.
    """
    from jiwer import cer, wer
    from section4.sfs import sfs as compute_sfs

    pipeline = HybridOCRPipeline(llm_transcriber=llm_transcriber)

    baseline = pipeline.process_image(image_path, use_llm=False)
    hybrid = pipeline.process_image(image_path, use_llm=(llm_transcriber is not None))

    return {
        "baseline": {
            "text": baseline.full_text,
            "cer": cer(ground_truth, baseline.full_text),
            "wer": wer(ground_truth, baseline.full_text),
            "sfs": compute_sfs(ground_truth, baseline.full_text),
        },
        "hybrid": {
            "text": hybrid.full_text,
            "cer": cer(ground_truth, hybrid.full_text),
            "wer": wer(ground_truth, hybrid.full_text),
            "sfs": compute_sfs(ground_truth, hybrid.full_text),
            "low_conf_regions": hybrid.low_conf_regions,
            "llm_accepted": hybrid.llm_accepted,
            "llm_rejected": hybrid.llm_rejected,
            "sfs_scores_per_region": hybrid.sfs_scores,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Hybrid OCR: Tesseract + LLM fallback for low-confidence regions."
    )
    parser.add_argument("image", help="Path to image file")
    parser.add_argument(
        "--ground-truth", default=None,
        help="Optional ground truth text for evaluation comparison",
    )
    parser.add_argument(
        "--threshold", type=float, default=CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold (0–100, default {CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Run Tesseract-only baseline (no LLM calls)",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    if args.no_llm or not os.getenv("ANTHROPIC_API_KEY"):
        transcriber = None
        if not args.no_llm:
            logger.warning("ANTHROPIC_API_KEY not set — running Tesseract-only baseline")
    else:
        transcriber = AnthropicVisionTranscriber()

    pipe = HybridOCRPipeline(
        llm_transcriber=transcriber,
        confidence_threshold=args.threshold,
    )
    result = pipe.process_image(args.image, use_llm=(transcriber is not None))

    if args.json:
        out = {
            "full_text": result.full_text,
            "low_conf_regions": result.low_conf_regions,
            "llm_accepted": result.llm_accepted,
            "llm_rejected": result.llm_rejected,
            "sfs_scores": result.sfs_scores,
        }
        if args.ground_truth:
            from jiwer import cer, wer
            from section4.sfs import sfs as compute_sfs
            out["cer"] = cer(args.ground_truth, result.full_text)
            out["wer"] = wer(args.ground_truth, result.full_text)
            out["sfs"] = compute_sfs(args.ground_truth, result.full_text)
        print(json.dumps(out, indent=2))
    else:
        print(f"\nExtracted text:\n{result.full_text}")
        print(f"\nDiagnostics:")
        print(f"  Low-confidence regions : {result.low_conf_regions}")
        print(f"  LLM calls accepted     : {result.llm_accepted}")
        print(f"  LLM calls rejected     : {result.llm_rejected}")
        if result.sfs_scores:
            print(f"  SFS per region         : {[round(s,3) for s in result.sfs_scores]}")
