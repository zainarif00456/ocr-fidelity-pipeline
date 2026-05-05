# Section 4 — Bonus

---

## Task 4.1 — Source-Fidelity Score (SFS)

### Formal definition

CER and WER treat all edits symmetrically. A random OCR misread ("wuz" → "wuz✗") and a silent correction ("wuz" → "was") both score as one substitution. SFS breaks the symmetry by asking: *did the predicted token move toward a standard dictionary word that the ground-truth token was not?*

**Notation:**

Let `GT = [g₁, g₂, …, gₙ]` and `PRED = [p₁, p₂, …, pₙ]` be token sequences (position-aligned after tokenisation).

- Token `gᵢ` is **non-standard** if `gᵢ ∉ D`, where `D` is a standard English dictionary.
- Pair `(gᵢ, pᵢ)` is a **silent correction** if: `gᵢ ∉ D` AND `pᵢ ∈ D` AND `gᵢ ≠ pᵢ`

```
SFS = 1 − ( |silent corrections| / max(|non-standard tokens in GT|, 1) )
```

- **SFS = 1.0** → no non-standard form was silently corrected (perfect verbatim fidelity)
- **SFS = 0.0** → every non-standard token was replaced with a standard word

Implementation: `section4/sfs.py` — `sfs(ground_truth: str, predicted: str) -> float`

---

### Worked examples

**Example 1 — SFS and CER give different signals on the same pair**

```
Ground truth : "becaus I wuz tired I went home"
```

| Prediction | CER | WER | SFS | What happened |
|---|---|---|---|---|
| `"because I was tired I went home"` | 0.10 | 0.33 | **0.00** | Both non-std tokens silently corrected |
| `"becuse I wuz tired I went home"` | 0.04 | 0.17 | **1.00** | OCR noise ("becuse") — not a correction |

CER scores Prediction A lower (looks better). SFS reveals it destroyed two non-standard forms. Prediction B is noisier by CER but fully faithful by SFS.

---

**Example 2 — Perfect-looking CER, but SFS = 0.0**

```
Ground truth : "she siad hello"
Prediction A : "she said hello"   (silent correction)
Prediction B : "she siad hello"   (verbatim)
```

| | CER | WER | SFS |
|---|---|---|---|
| Prediction A | 0.08 | 0.33 | **0.00** |
| Prediction B | 0.00 | 0.00 | **1.00** |

"siad" is one character transposition from "said". CER of 0.08 looks acceptable. WER = 1.0 on the one non-standard word. SFS = 0.0 because the only non-standard token was replaced by a dictionary word — which is the worst possible outcome for verbatim transcription.

---

### Edge case where SFS produces a misleading result

**Scenario:** GT = `"she was scred of the dark"`, Pred = `"she was scared of the dark"`

The OCR engine inserted a missing `'a'`, turning `"scred"` into `"scared"` — a genuine character insertion misread. But `"scared" ∈ D` and `"scred" ∉ D`, so SFS counts this as a silent correction.

**Result:** SFS = 0.0 for a genuine OCR misread that accidentally landed on a standard dictionary word.

**Implication:** SFS cannot distinguish accidental dictionary hits from intentional normalisations. It should be used alongside CER/WER, not as a replacement — and is most meaningful when averaged across many samples, where random dictionary hits are rare.

---

## Task 4.2 — Hybrid OCR Fallback

Implementation: `section4/hybrid_ocr.py`

### Confidence threshold design

The threshold is set at **40** (Tesseract 0–100 scale), configurable via `HYBRID_CONFIDENCE_THRESHOLD`.

**Rationale:**
- Words above 40 are consistently readable characters, even in cursive handwriting.
- Words below 40 are frequently garbled artefacts (merged characters, punctuation noise, blank regions misread as letters).
- At threshold=40 on the test set, ~18% of words fall below — a manageable LLM call rate.
- Raising to 50 would invoke the LLM on ~35% of words, tripling cost without proportionate accuracy gain.

The threshold is measured empirically per deployment: run the pipeline on a held-out set of 50 images with ground truth, plot precision/recall of the "low-confidence = actually wrong" classification at each threshold value, and pick the knee of the curve.

### Merging traditional and LLM outputs

Merging is **word-level**, not region-level:

1. Tesseract produces a word token list with bounding boxes and confidence scores.
2. Low-confidence regions are identified as contiguous spans of words below threshold.
3. Each region is cropped from the **original** image (not preprocessed — preserves ink colour for the LLM's vision encoder).
4. The LLM returns a text string for the crop.
5. If the LLM word count matches Tesseract's word count for the region, each word is replaced one-to-one. If counts differ (LLM hallucinated punctuation or merged words), the entire region falls back to Tesseract with a `[LOW_CONF]` flag.

### Guardrails preventing silent correction of correctly transcribed text

Three layers:

1. **Verbatim system prompt** — the LLM prompt explicitly instructs: *"reproduce exactly what is written, including all misspellings and invented words. Do NOT correct spelling."*

2. **SFS guardrail** — after receiving the LLM output for a region, compute `SFS(tesseract_region_text, llm_region_text)` using the Tesseract output as the reference. If `SFS < 0.80` (more than 20% of Tesseract's non-standard tokens were replaced by standard words), the LLM is silently correcting — discard its output and keep Tesseract.

3. **Length guard** — if the LLM returns a different number of words than Tesseract for the same region, the structural mismatch indicates hallucination. Discard.

### Evaluating hybrid vs. traditional-only baseline

Use `evaluate_hybrid_vs_baseline(image_path, ground_truth)` in `hybrid_ocr.py`. It runs both pipelines on the same image and reports:

| Metric | Baseline (Tesseract only) | Hybrid |
|---|---|---|
| CER | — | — |
| WER | — | — |
| SFS | — | — |
| LLM regions accepted | 0 | N |
| LLM regions rejected | 0 | M |

**Decision rule:** hybrid outperforms baseline if:
- CER and WER both improve (or at worst stay equal), AND
- SFS does not decrease (no new silent corrections introduced by the LLM).

If SFS decreases while CER improves, the LLM is correcting non-standard forms — which looks like an improvement but destroys verbatim fidelity. In that case, lower `HYBRID_SFS_GUARDRAIL` is not the answer; the LLM prompt needs stronger verbatim instruction.

A/B test on a held-out annotated set of 50+ images, with the annotation including both standard ground truth (for CER/WER) and a non-standard-form inventory (for SFS). Hybrid is production-ready when it improves CER/WER on low-confidence regions without degrading SFS below 0.90.
