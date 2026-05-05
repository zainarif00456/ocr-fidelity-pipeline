# Section 3 — System Design & Model Lifecycle

---

## Task 3.1 — End-to-End Architecture

### Component diagram

```
┌──────────────────────────────────────────────────────────┐
│  CLIENT                                                   │
│  POST /upload  →  image file + metadata                  │
│  GET  /results/{job_id}  →  structured sentence results  │
└───────────────────────┬──────────────────────────────────┘
                        │ HTTP
                        ▼
┌──────────────────────────────────────────────────────────┐
│  REST API  (FastAPI)                                      │
│  - Validates image format and size                        │
│  - Stores raw image to object storage (S3)               │
│  - Publishes job_id + S3 key to OCR Queue                │
│  - Returns 202 Accepted + job_id immediately             │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│  OCR QUEUE  (SQS / Redis Streams)                         │
│  Message: { job_id, s3_key, page_num }                   │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│  OCR WORKER POOL  (traditional CV only — no LLMs)        │
│  - Downloads image from S3                               │
│  - Runs preprocessing pipeline (ruling-line removal,     │
│    CLAHE, denoise, deskew, adaptive binarize)            │
│  - Runs Tesseract LSTM (PSM 6, OEM 1)                    │
│  - Extracts sentences + per-word confidence              │
│  - Flags low-confidence regions                          │
│  - Writes { job_id, sentences, confidence_flags } to DB  │
│  - Publishes sentence list to Classification Queue       │
│                                                          │
│  ← OCR step ends here →                                  │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│  CLASSIFICATION QUEUE  (SQS / Redis Streams)             │
│  Message: { job_id, sentences[] }                        │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│  CLASSIFICATION WORKER POOL  (LLM-based agents)          │
│  - Classifier Agent: batch classification                │
│  - Embedded Sentence Agent: per-Incomplete resolution    │
│  - Exponential back-off on 429s                         │
│  - Writes final labels to DB                             │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│  RESULTS DATABASE  (PostgreSQL)                           │
│  Tables: jobs, pages, sentences, classifications         │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│  GET /results/{job_id}  →  JSON with sentences +         │
│  labels + confidence scores                              │
└──────────────────────────────────────────────────────────┘
```

### Throughput sizing

500 images/hour = ~8.3 images/minute = ~1 image every 7 seconds. OCR on CPU takes ~2–3s per page. 4 OCR worker instances handle this comfortably with headroom. Classification is API-bound; batch size of 20 sentences per LLM call keeps round-trips low.

### Failure point 1: OCR worker crash mid-job

**Detection:** Dead-letter queue (DLQ) catches messages that fail after 3 retries. Worker heartbeat metric (`ocr_worker_alive`) alerts if any worker stops emitting heartbeats for >60s.

**Recovery:** DLQ consumer replays the failed message. Because the OCR result is only written to DB after full completion, replaying is idempotent — partial results are never committed. If an image consistently fails (e.g. corrupt file), move it to a manual-review bucket and mark the job `failed` in DB.

### Failure point 2: LLM rate limiting at burst load

**Detection:** 429 response rate metric (`classifier_429_rate`). Alert if >5% of requests are rate-limited over any 5-minute window.

**Recovery:** Exponential back-off is already implemented in the classifier. For sustained overload, the Classification Queue acts as a buffer — classification workers slow down without losing messages. If queue depth exceeds threshold, horizontally scale classification workers within the rate limit budget, or reduce batch size to spread load across more requests with smaller payloads.

### OCR quality monitoring for verbatim transcription

Three real-time signals:

1. **Mean per-word confidence** per job — alert if rolling average drops below baseline (computed on first 100 jobs). A sudden drop indicates image quality change or preprocessing regression.

2. **Low-confidence region rate** — fraction of words flagged as low-confidence per page. Track as a time series; trending upward indicates degradation.

3. **Non-standard Form Preservation Rate (NFPR)** on a held-out canary set — a curated set of 50 images with known non-standard ground truth, run through the pipeline on every deployment. Alert if NFPR drops below 0.90. This directly measures the silent-normalisation failure mode that CER/WER cannot detect.

---

## Task 3.2 — Classification Model Deprecation

### Migration plan

1. **Week 1: Benchmark all three candidates** on existing labeled test set (200 sentences with gold labels). Run each candidate with identical prompts used by the current model. Record F1, precision, and recall per category — especially on Incomplete.

2. **Week 2: Incomplete-path stress test** — run a curated suite of ≥50 Incomplete sentences through each candidate, including: fragments-with-embedded-clauses, fragments-without, ambiguous subordinate clauses. Score Embedded Agent routing accuracy for each candidate.

3. **Week 3: Select candidate** — pick the model with highest Incomplete recall (≥0.75) and overall F1 within 2% of current model. If no candidate meets the threshold, escalate before proceeding.

4. **Weeks 4–8: Shadow mode** — run selected candidate alongside current model on all production traffic. Collect both outputs; only current model's output is served. Compare disagreement rate daily.

5. **Week 9: Canary at 5%** — route 5% of production traffic to new model. Monitor disagreement rate, latency, and 429 rate for 1 week.

6. **Weeks 10–11: Ramp to 25% → 100%** if canary metrics are stable. Kill current model after 1 week at 100%.

### Rollout strategy

**Shadow mode first, then canary.** Shadow mode is zero-risk — users never see the new model's output. It reveals systematic disagreements (not just error rate) before any production exposure. Canary is used to catch latency regressions and rate-limit behaviour at real load.

**Migrate agents independently.** Migrate Classifier Agent first. Validate that Incomplete routing rate is stable (within ±10% of baseline) before migrating Embedded Sentence Agent. Simultaneous migration doubles the risk surface — if anything goes wrong, it is impossible to isolate which agent caused the regression.

### Minimum test suite before switching production traffic

- Full 200-sentence labeled evaluation set (F1 must be within 2% of current model)
- ≥50 Incomplete sentences: 25 with recoverable embedded clauses, 25 without
- 10 examples where Embedded Agent should find multiple embedded sentences (Rule 5 test)
- 5 examples where Embedded Agent finds an embedded sentence that is itself Incomplete (Rule 6 test)
- Rate-limit retry test: mock 3 consecutive 429 responses followed by success; verify exponential back-off and correct final result
- Latency p99 under simulated 500-image/hour load must not exceed current model p99 by more than 20%

---

## Task 3.3 — Fidelity vs. Correction Trade-off

### Why CER/WER fail to detect silent normalisation

CER and WER measure edit distance between ground truth and predicted output. They treat all edits symmetrically: "wuz" → "wuz✗" (random OCR noise, 1 substitution) and "wuz" → "was" (silent correction, 1 substitution) score identically. Both register as one word error.

The problem is directional. Random OCR noise is detectable downstream because the output is clearly wrong ("wuz✗" is not a dictionary word). Silent normalisation produces plausible standard English — "was" passes every downstream spell-check and language model fluency check. A pipeline that silently corrects "becaus" → "because", "scred" → "scared", "siad" → "said" can achieve excellent CER/WER scores while systematically destroying the very non-standard forms that the verbatim-transcription requirement exists to preserve.

### Preprocessing and post-processing safeguards

1. **No language model post-processing.** Do not pass OCR output through any autocorrect, spell-checker, or LLM text-cleaning step. The OCR output — however noisy — is the ground truth for the verbatim requirement.

2. **Character-set constraint.** Whitelist only characters plausible in handwritten English. Do not map unknown characters to visually similar standard characters (e.g., do not map "ə" to "e").

3. **Dictionary proximity alert.** After OCR, flag any token that (a) differs from the ground-truth token and (b) is a valid standard-English dictionary word. This is a signal that the engine may have corrected rather than misread.

4. **Confidence-gated output.** Low-confidence regions are flagged and kept verbatim rather than silently dropped or replaced. The flag propagates to downstream consumers so they know to treat those tokens with caution.

### NFPR metric and CI/CD integration

**Non-standard Form Preservation Rate (NFPR):**

```
NFPR = |{t ∈ GT_nonstandard : t appears verbatim in predicted}| / |GT_nonstandard|
```

where `GT_nonstandard` is the set of tokens in ground truth that do not appear in a standard English dictionary.

A curated canary set of 50 handwritten samples with known non-standard forms (intentional misspellings, invented words, dialectal spellings) is maintained in the test suite. On every pipeline deployment:

1. Run canary set through the full pipeline.
2. Compute NFPR. If NFPR < 0.90, fail the deployment.
3. Report NFPR alongside CER/WER in the CI dashboard.

This makes silent normalisation a blocking regression rather than an invisible quality degradation. The threshold of 0.90 allows for genuine OCR misreads of non-standard tokens (unavoidable at current accuracy levels) while blocking any deployment that systematically corrects them.
