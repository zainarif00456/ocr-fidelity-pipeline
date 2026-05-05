# Section 1 — OCR Pipeline: Writeup

---

## Task 1.1 — Preprocessing Step Justifications

### Steps Implemented

**1. Ruling-line removal**
Notebook ruled lines and margin lines are long horizontal/vertical dark strokes that interfere with adaptive thresholding block statistics and corrupt Tesseract's line-finding. Detected via morphological erosion with a kernel ≥1/3 image width (only true full-width lines survive); detected pixels are replaced with background gray before any other step.

**2. CLAHE (Contrast Limited Adaptive Histogram Equalization)**
Handwritten ink is rarely uniform — illumination gradients from scanner light sources cause one side of the page to be darker than the other. CLAHE applies histogram equalization in small local tiles (`clipLimit=3.0, tileGridSize=16×16`) so faint strokes on bright regions and bold strokes on dark regions are both brought into a usable range, without the global blowout that standard histogram equalization causes.

**3. Denoising (median filter)**
Scanner sensors produce salt-and-pepper noise: isolated bright or dark pixels that are not part of the actual handwriting. A 3×3 median filter removes these without blurring stroke edges, unlike Gaussian blur which spreads the noise into adjacent pixels and softens letter boundaries before binarization.

**4. Deskew / rotation correction**
Handwritten documents are almost never placed perfectly flat on a scanner. Even 2–3° of tilt causes Tesseract's line-finding to misalign word bounding boxes, producing garbled multi-line merges. The projection profile method rotates the image at ±10° in 0.5° steps and selects the angle that maximises row-projection variance — sharp peaks in the histogram correspond to well-aligned text lines. Applied on grayscale before binarization to avoid rotation aliasing artifacts in the binary image.

**5. Adaptive binarization**
Global Otsu thresholding fails on handwriting because ink density and background brightness vary across the page. `cv2.adaptiveThreshold` with `ADAPTIVE_THRESH_GAUSSIAN_C` computes a per-pixel threshold from a 51×51 neighbourhood (`blockSize=51, C=15`). The large block size spans the illumination gradient across a full page width; the high C value (offset) ensures faint strokes are captured rather than washed to white.

**6. Stroke normalization (gentle dilation)**
After binarization, thin strokes sometimes have micro-gaps where ink was very faint. One iteration of dilation with a 2×2 elliptical kernel closes these gaps without significantly thickening strokes or merging adjacent characters. `MORPH_OPEN` (erode then dilate) was intentionally excluded — the erosion step consistently breaks thin handwriting strokes before the dilation can recover them.

### Step Considered but Excluded

**Line segmentation (horizontal projection profiling for per-line crops)**
Cropping each text line and running Tesseract in single-line mode (`--psm 7`) was evaluated. It correctly isolates lines but requires detecting line boundaries reliably — on heavily connected cursive where descenders from one line touch ascenders of the next, projection-based segmentation merges multiple lines into one crop. The resulting oversized crop sent to Tesseract as a "single line" performs worse than PSM 6 on the full page. Excluded because the prerequisite (accurate line boundary detection) is not reliably achievable on this handwriting style without a dedicated text-line segmentation model.

---

## Task 1.2 — OCR Engine Justification (≤150 words)

**Engine chosen: Tesseract 5 (LSTM, `--psm 6 --oem 1`)**

Tesseract 5's LSTM engine was selected after empirical evaluation against EasyOCR on the target handwriting samples. EasyOCR uses a CRAFT detector and CRNN recognizer trained primarily on printed and scene text; it returned near-zero useful output on connected cursive handwriting (confidence scores <0.1 on >90% of detected regions). Tesseract's LSTM, while also trained on printed text, degrades more gracefully on cursive — recovering isolated high-frequency words and partial phrases rather than producing entirely garbled output.

PSM 6 ("uniform block of text") is used because the input is always a single full handwritten page. `--oem 1` selects LSTM-only mode, which outperforms the legacy+LSTM combined mode on non-standard input. Per-word confidence scores are retrieved via TSV output, satisfying the low-confidence flagging requirement without additional post-processing.

**Known limitation:** Neither engine was designed for connected cursive child handwriting. Accuracy on this style remains low (~8% word accuracy on evaluation samples). A model fine-tuned on the IAM Handwriting Dataset or equivalent would be required for production-quality results on this input type.

---

## Task 1.3 — Evaluation Metrics Writeup (≤150 words)

**What the composite score captures:**
`Composite = 0.3×(1−CER) + 0.3×(1−WER) + 0.4×SentenceF1` captures both fine-grained character accuracy and structural recovery. The higher weight on Sentence F1 reflects that correct sentence boundaries matter more for downstream classification than individual character errors.

**What it misses:**
The composite score treats all character and word edits equally. It cannot distinguish between random OCR noise ("wuz" → "wuz✗") and silent normalisation ("wuz" → "was") — a correction that looks like an improvement by CER/WER but is categorically worse for verbatim transcription. A system that silently corrects non-standard forms scores better on this composite despite being less faithful to the source.

**Additional metric proposed: Non-standard Form Preservation Rate (NFPR)**
NFPR measures the fraction of out-of-dictionary tokens in the ground truth that appear verbatim in the predicted output. Standard CER/WER are insufficient because they are symmetric — they penalise random noise and silent correction equally, making it impossible to detect the specific failure mode that matters most for verbatim transcription.
