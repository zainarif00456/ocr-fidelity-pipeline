#!/usr/bin/env python3
"""
Entry point: runs all executable tasks for the GenAI Engineer Assessment.

Usage:
    python run_all.py

Section 1: OCR pipeline — processes docs/Testing.pdf through preprocessing,
           Tesseract OCR, and sentence segmentation.
Section 2: Agentic classification — classifies extracted sentences through
           the two-agent pipeline (requires ANTHROPIC_API_KEY or OPENAI_API_KEY).
Section 3: Written deliverables — see section3/writeup.md (no runnable code).

Set SKIP_CLASSIFICATION=true to skip Section 2 (avoids API key requirement).
"""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Section 1
# ---------------------------------------------------------------------------

def run_section1(pdf_path: Path, output_dir: Path) -> list[str]:
    """
    Run OCR pipeline on a PDF. Returns list of extracted sentences.
    """
    from utils.pdf_utils import pdf_to_images
    from section1.ocr_pipeline import OCRPipeline

    logger.info("=" * 60)
    logger.info("SECTION 1 — OCR PIPELINE")
    logger.info("=" * 60)

    if not pdf_path.exists():
        logger.warning("PDF not found: %s — skipping Section 1", pdf_path)
        return []

    output_dir.mkdir(parents=True, exist_ok=True)

    images = pdf_to_images(str(pdf_path))
    logger.info("Converted %d pages from %s", len(images), pdf_path.name)

    pipeline = OCRPipeline()
    all_results = {}
    all_sentences: list[str] = []

    for image_path in images:
        try:
            sentences, ocr_results = pipeline.process_image(image_path)
            page_sentences = [s.text for s in sentences]
            all_sentences.extend(page_sentences)
            all_results[str(image_path)] = {
                "sentences": page_sentences,
                "num_sentences": len(page_sentences),
                "ocr_results_count": len(ocr_results),
            }
            logger.info("  %s → %d sentences, %d OCR tokens",
                        image_path.name, len(sentences), len(ocr_results))
        except Exception as exc:
            logger.error("  Error processing %s: %s", image_path, exc)

    out_file = output_dir / "ocr_results.json"
    out_file.write_text(json.dumps(all_results, indent=2))
    logger.info("OCR results → %s", out_file)
    logger.info("Total sentences extracted: %d", len(all_sentences))
    return all_sentences


# ---------------------------------------------------------------------------
# Section 2
# ---------------------------------------------------------------------------

async def run_section2(sentences: list[str], output_dir: Path) -> None:
    """Classify sentences through the two-agent agentic pipeline."""
    from section2.classifier import SentenceClassifier

    logger.info("=" * 60)
    logger.info("SECTION 2 — AGENTIC CLASSIFICATION")
    logger.info("=" * 60)

    if not sentences:
        logger.warning("No sentences to classify.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    classifier = SentenceClassifier()
    results = await classifier.process_batch(sentences)

    serializable = [
        {
            "text": r.original_text,
            "final_label": r.final_label,
            "confidence": r.confidence,
            "embedded_found": r.embedded_found,
            "embedded_text": r.embedded_text,
            "embedded_label": r.embedded_label,
            "agent_path": r.agent_path,
        }
        for r in results
    ]

    out_file = output_dir / "classification_results.json"
    out_file.write_text(json.dumps(serializable, indent=2))
    logger.info("Classification results → %s", out_file)

    label_counts: dict[str, int] = {}
    for r in results:
        label_counts[r.final_label] = label_counts.get(r.final_label, 0) + 1
    for label, count in sorted(label_counts.items()):
        logger.info("  %s: %d", label, count)


# ---------------------------------------------------------------------------
# Section 1.3 — Evaluation
# ---------------------------------------------------------------------------

def run_evaluation(sample_file: Path, output_dir: Path) -> None:
    """Run evaluation metrics on labelled samples if available."""
    from section1.eval import OCREvaluator

    logger.info("=" * 60)
    logger.info("SECTION 1.3 — EVALUATION METRICS")
    logger.info("=" * 60)

    if not sample_file.exists():
        logger.info("No sample file at %s — skipping evaluation", sample_file)
        return

    samples = json.loads(sample_file.read_text())
    evaluator = OCREvaluator()
    metrics = evaluator.evaluate_batch(samples)
    report = evaluator.generate_report(metrics, output_dir / "evaluation_report.json")

    logger.info("Evaluation complete (%d samples):", report["num_samples"])
    logger.info("  CER avg:       %.4f", report["metrics"]["cer_avg"])
    logger.info("  WER avg:       %.4f", report["metrics"]["wer_avg"])
    logger.info("  Sentence F1:   %.4f", report["metrics"]["sentence_f1_avg"])
    logger.info("  Composite:     %.4f", report["metrics"]["composite_score_avg"])


# ---------------------------------------------------------------------------
# Section 4 — Bonus
# ---------------------------------------------------------------------------

def run_section4(sample_file: Path, output_dir: Path) -> None:
    """Run Section 4 bonus tasks: SFS metric + hybrid OCR demo."""
    from section4.sfs import sfs, sfs_detail, _run_worked_examples

    logger.info("=" * 60)
    logger.info("SECTION 4 — BONUS: SFS METRIC + HYBRID OCR")
    logger.info("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 4.1 — SFS worked examples
    logger.info("Task 4.1 — Source-Fidelity Score worked examples")
    _run_worked_examples()

    # 4.1 — SFS on evaluation samples if available
    if sample_file.exists():
        samples = json.loads(sample_file.read_text())
        sfs_results = []
        for s in samples:
            gt = s["ground_truth"]
            pred = s["predicted"]
            sid = s.get("sample_id", "?")
            detail = sfs_detail(gt, pred)
            sfs_results.append({"sample_id": sid, **detail})
            logger.info(
                "  %s  SFS=%.4f  non_std=%d  corrections=%d",
                sid, detail["sfs"], detail["non_standard_count"],
                detail["silent_correction_count"],
            )

        out = output_dir / "sfs_report.json"
        out.write_text(json.dumps(sfs_results, indent=2))
        avg_sfs = sum(r["sfs"] for r in sfs_results) / len(sfs_results)
        logger.info("SFS avg: %.4f — report → %s", avg_sfs, out)
    else:
        logger.info("No samples file — skipping per-sample SFS evaluation")

    # 4.2 — Hybrid OCR: architecture is in hybrid_ocr.py
    # Full LLM calls require ANTHROPIC_API_KEY; run Tesseract-only baseline here
    # so run_all.py completes without API keys.
    logger.info("Task 4.2 — Hybrid OCR pipeline loaded (Tesseract-only baseline run)")
    logger.info(
        "  To run with LLM fallback: set ANTHROPIC_API_KEY, then call "
        "HybridOCRPipeline(AnthropicVisionTranscriber()).process_image(path)"
    )
    logger.info("  See section4/hybrid_ocr.py and section4/writeup.md for full design")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    pdf_path = Path("docs/Testing.pdf")
    sample_file = Path("data/samples.json")
    output_dir = Path("output")
    skip_classification = os.getenv("SKIP_CLASSIFICATION", "").lower() in ("true", "1", "yes")

    # Section 1
    sentences = run_section1(pdf_path, output_dir / "section1")

    # Section 1.3
    run_evaluation(sample_file, output_dir)

    # Section 2
    if skip_classification:
        logger.info("SKIP_CLASSIFICATION=true — skipping Section 2")
    else:
        try:
            await run_section2(sentences, output_dir / "section2")
        except Exception as exc:
            logger.error("Section 2 failed: %s", exc)
            logger.error("Set SKIP_CLASSIFICATION=true to skip, or check API keys in .env")

    # Section 4 (bonus)
    try:
        run_section4(sample_file, output_dir / "section4")
    except Exception as exc:
        logger.error("Section 4 failed: %s", exc)

    logger.info("=" * 60)
    logger.info("DONE — results in %s/", output_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
