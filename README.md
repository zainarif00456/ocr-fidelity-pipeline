# GenAI Engineer Assessment — OCR + Agentic NLP Pipeline

Handwritten document transcription via traditional OCR, sentence classification via a two-agent LLM pipeline, and a Source-Fidelity Score metric for detecting silent normalisation.

---

## Project Structure

```
.
├── section1/                      # OCR pipeline (Task 1.1, 1.2, 1.3)
│   ├── preprocessing.py           # Image preprocessing (deskew, CLAHE, binarize, etc.)
│   ├── ocr_pipeline.py            # Tesseract OCR + sentence segmentation
│   ├── eval.py                    # CER, WER, Sentence F1, composite, SFS metrics
│   └── writeup.md                 # Design justifications and analysis
├── section2/                      # Agentic NLP (Task 2.1, 2.2, 2.3)
│   ├── classifier.py              # Two-agent classification pipeline
│   ├── classifier_agent.md        # Classifier Agent system prompt
│   ├── embedded_sentence_agent.md # Embedded Sentence Agent system prompt
│   └── writeup.md                 # Agent design, error analysis
├── section3/                      # System design (Task 3.1, 3.2, 3.3)
│   └── writeup.md                 # Architecture, deprecation strategy, fidelity essay
├── section4/                      # Bonus (Task 4.1, 4.2)
│   ├── sfs.py                     # Source-Fidelity Score — formal definition + CLI
│   ├── hybrid_ocr.py              # Hybrid Tesseract + LLM OCR fallback
│   └── writeup.md                 # SFS formal definition, hybrid OCR design
├── utils/                         # Shared utilities
│   ├── types.py                   # Dataclasses (OCRResult, SentenceResult, etc.)
│   ├── image_utils.py             # Deskew helpers
│   └── pdf_utils.py               # PDF → image conversion (PyMuPDF)
├── prompts/                       # LLM system prompts (loaded at runtime)
│   ├── classifier_agent.md
│   └── embedded_sentence_agent.md
├── tests/
│   ├── section1/test_section1.py  # 26 tests: preprocessing, OCR, eval metrics
│   ├── section2/test_section2.py  # 25 tests: classifier, routing, retry, recovery
│   └── section4/test_section4.py  # 26 tests: SFS metric, hybrid OCR components
├── data/
│   └── samples.json               # Evaluation samples (ground truth + predicted pairs)
├── docs/
│   └── Testing.pdf                # Input handwritten document (3 pages)
├── run_all.py                     # Entry point — runs all sections end-to-end
├── pyproject.toml                 # Poetry dependencies
└── .env.example                   # Environment variable template
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Tesseract OCR: `sudo apt install tesseract-ocr`
- Poetry: `pip install poetry`

### Setup

```bash
# 1. Create environment
conda create -n hand-writing python=3.11 -y
conda activate hand-writing

# 2. Install dependencies
poetry install

# 3. Download spaCy model (one-time)
python -m spacy download en_core_web_sm

# 4. Configure API keys
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY or OPENAI_API_KEY
```

### Run Everything

```bash
# Full pipeline (OCR + classification + eval + bonus)
python run_all.py

# Skip Section 2 classification (no API key needed)
SKIP_CLASSIFICATION=true python run_all.py
```

**Output files:**
```
output/section1/ocr_results.json        # Per-page sentences + OCR token counts
output/evaluation_report.json           # CER, WER, F1, composite per sample
output/section2/classification_results.json  # Per-sentence labels + agent paths
output/section4/sfs_report.json         # Source-Fidelity Score per sample
```

---

## Running Individual Components

### Section 1 — OCR

```python
from section1.ocr_pipeline import OCRPipeline

pipeline = OCRPipeline()
sentences, ocr_results = pipeline.process_image("path/to/image.png")
for s in sentences:
    print(f"[conf={s.confidence:.2f}] {s.text}")
```

### Section 1.3 — Evaluation CLI

```bash
# Prints per-sample and aggregate CER / WER / F1 / Composite table
python section1/eval.py data/samples.json

# Save JSON report
python section1/eval.py data/samples.json --output output/eval.json
```

### Section 2 — Classification

```python
import asyncio
from section2.classifier import classify_simple

async def main():
    results = await classify_simple(["The dog barked.", "Because she ran."])
    for r in results:
        print(r["final_label"], r["agent_path"])

asyncio.run(main())
```

### Section 4 — SFS Metric

```bash
# Worked examples + edge case demonstration
python section4/sfs.py examples

# Score a single pair
python section4/sfs.py score "she wuz tired" "she was tired"

# Evaluate a samples file
python section4/sfs.py eval data/samples.json --detail
```

### Section 4 — Hybrid OCR

```bash
# Tesseract-only baseline (no API key needed)
python section4/hybrid_ocr.py docs/Testing.pdf --no-llm

# With LLM fallback on low-confidence regions (requires ANTHROPIC_API_KEY)
python section4/hybrid_ocr.py path/to/image.png --json
```

---

## Tests

```bash
# All 77 tests
pytest tests/ -v

# By section
pytest tests/section1/ -v
pytest tests/section2/ -v
pytest tests/section4/ -v

# With coverage
pytest tests/ --cov=section1 --cov=section2 --cov=section4 --cov=utils --cov-report=html
```

---

## Configuration

### API Keys

```bash
# .env (copy from .env.example)
ANTHROPIC_API_KEY=sk-ant-...   # Anthropic Claude
OPENAI_API_KEY=sk-...          # OpenAI GPT (alternative)
LLM_PROVIDER=anthropic         # "anthropic" | "openai" (auto-detects if unset)
```

### Rate Limiting

```bash
LLM_REQUEST_DELAY=0.5    # Seconds between batch requests (default: 0.5)
LLM_BATCH_SIZE=5         # Sentences per API call (default: 5)
SKIP_CLASSIFICATION=true # Skip Section 2 entirely
```

### Hybrid OCR Thresholds

```bash
HYBRID_CONFIDENCE_THRESHOLD=40   # Tesseract conf below which LLM is called (0–100)
HYBRID_SFS_GUARDRAIL=0.80        # Min SFS for LLM output to be accepted
```

---

## Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| OCR engine | Tesseract 5 (LSTM, PSM 6, OEM 1) | EasyOCR returned <0.1 conf on >90% of cursive regions; Tesseract degrades more gracefully and exposes per-word TSV confidence natively |
| Sentence segmentation | spaCy rule-based sentencizer | Deterministic, no LLM calls, respects abbreviations |
| Agent framework | Hand-rolled async orchestrator | Routing is fully deterministic — LangGraph adds dependency overhead with no benefit |
| Retry | `tenacity` exponential back-off | Handles HTTP 429 transparently; configurable per provider |
| SFS dictionary | `/usr/share/dict/words` (73k words) | System-available, no extra deps, sufficient coverage for non-standard form detection |

---

## Key Features by Section

### Section 1

- **6-step preprocessing**: ruling-line removal → CLAHE → median denoise → deskew → adaptive binarize → stroke normalization
- **Low-confidence flagging**: words below threshold 40 logged as warnings, never silently dropped
- **Header stripping**: pattern-based (name, date, school, class) on first 4 lines only
- **Eval CLI**: `python section1/eval.py samples.json` prints CER / WER / F1 / Composite table

### Section 2

- **Routing enforced in code**: Embedded Agent called only when Classifier returns `Incomplete` — orchestrator decides, not a prompt
- **Missing-item recovery**: if batch response count mismatches, missing sentences re-routed individually
- **`agent_path` tracking**: every result records exactly which agents were invoked
- **`final_label` correctness**: Embedded Agent's embedded type (Simple/Compound/etc.) becomes the final label — never "Complete"

### Section 4 (Bonus)

- **SFS formal definition**: `1 − (silent_corrections / non_standard_count)` — distinguishes OCR noise from silent normalisation, unlike CER/WER
- **Hybrid OCR guardrails**: SFS check + word-count length guard prevent LLM from correcting text Tesseract got right
- **Two worked examples** showing where SFS and CER diverge, plus one documented edge case

---

## Known Limitations

1. **Handwriting accuracy**: Tesseract is not fine-tuned for cursive child handwriting. Word accuracy on the test set is low (~8%). A model trained on IAM Handwriting Dataset would be required for production quality.
2. **Sentence segmentation**: spaCy's sentencizer relies on punctuation. Handwritten text with missing full stops produces single long sentences.
3. **SFS edge case**: OCR misreads that accidentally land on a dictionary word are incorrectly flagged as silent corrections (documented in `section4/writeup.md`).
4. **Thread safety**: `SentenceClassifier` is async-safe within a single event loop. For multi-threaded use, create one instance per thread.

---

## Documentation

- [`section1/writeup.md`](section1/writeup.md) — preprocessing step justifications, OCR engine choice, eval metric analysis
- [`section2/writeup.md`](section2/writeup.md) — agent prompts rationale, hard-to-classify examples, error analysis (confusion matrix)
- [`section3/writeup.md`](section3/writeup.md) — production architecture, failure modes, model deprecation strategy, fidelity essay
- [`section4/writeup.md`](section4/writeup.md) — SFS formal definition, worked examples, hybrid OCR design
