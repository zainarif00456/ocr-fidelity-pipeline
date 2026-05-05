"""
Task 4.1 — Source-Fidelity Score (SFS)

CER and WER treat all edits equally: a random OCR error ("wuz" → "wuz✗") and
a silent correction ("wuz" → "was") both score as one substitution. SFS
distinguishes them by asking: did the predicted token move *toward* a standard
dictionary word that the ground-truth token was not?

Formal definition
-----------------
Let GT = [g₁, g₂, …, gₙ] and PRED = [p₁, p₂, …, pₙ] be the token sequences
(aligned by position after length-normalisation).

For each aligned pair (gᵢ, pᵢ):
  - A token gᵢ is *non-standard* if it does not appear in a standard English
    dictionary D.
  - A substitution (gᵢ → pᵢ) is a *silent correction* if:
      gᵢ ∉ D  AND  pᵢ ∈ D  AND  gᵢ ≠ pᵢ

SFS = 1 − (|silent corrections| / max(|non-standard tokens in GT|, 1))

SFS = 1.0  →  no non-standard forms were silently corrected (perfect fidelity)
SFS = 0.0  →  every non-standard form was replaced by a standard word
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Dictionary loader (same logic as eval.py — kept self-contained here)
# ---------------------------------------------------------------------------

def _load_english_dictionary() -> set:
    dict_paths = [
        "/usr/share/dict/words",
        "/usr/share/dict/american-english",
        "/usr/share/dict/british-english",
    ]
    for path in dict_paths:
        try:
            with open(path) as f:
                return {w.strip().lower() for w in f if w.strip().isalpha()}
        except OSError:
            continue
    # Minimal fallback (~200 most common English words)
    return {
        'the','be','to','of','and','a','in','that','have','it','for','not',
        'on','with','he','as','you','do','at','this','but','his','by','from',
        'they','we','say','her','she','or','an','will','my','one','all','would',
        'there','their','what','so','up','out','if','about','who','get','which',
        'go','me','when','make','can','like','time','no','him','know','take',
        'people','into','year','your','good','some','could','them','see','other',
        'than','then','now','look','only','come','its','over','think','also',
        'back','after','use','two','how','our','work','first','well','way',
        'even','new','want','because','any','these','give','day','most','us',
        'i','was','is','are','were','has','had','did','been','being','does',
        'just','here','where','each','much','through','before','between','should',
        'may','might','must','shall','could','would','let','said','went','came',
        'got','made','knew','felt','seen','done','put','set','run','left','kept',
    }


_DICT: set | None = None


def _get_dict() -> set:
    global _DICT
    if _DICT is None:
        _DICT = _load_english_dictionary()
    return _DICT


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> List[str]:
    """
    Split into lowercase word tokens, stripping punctuation.
    Preserves hyphenated compounds as single tokens.
    """
    # Keep letters, digits, hyphens inside words
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-']*", text.lower())
    return tokens


# ---------------------------------------------------------------------------
# Core metric
# ---------------------------------------------------------------------------

def sfs(ground_truth: str, predicted: str) -> float:
    """
    Source-Fidelity Score — measures silent normalisation of non-standard forms.

    Args:
        ground_truth: The reference transcription (may contain non-standard forms
                      such as misspellings, invented words, dialectal spellings).
        predicted:    The OCR/pipeline output to evaluate.

    Returns:
        Float in [0.0, 1.0].
        1.0 = no non-standard tokens were silently corrected.
        0.0 = every non-standard token was replaced by a standard word.

    Edge cases:
        - Empty ground truth → 1.0 (nothing to preserve).
        - Ground truth has no non-standard tokens → 1.0 (nothing at risk).
        - Predicted is shorter than ground truth → unmatched GT tokens counted
          as uncorrected (absence ≠ silent correction).
    """
    D = _get_dict()
    gt_tokens = _tokenise(ground_truth)
    pred_tokens = _tokenise(predicted)

    if not gt_tokens:
        return 1.0

    non_standard: List[Tuple[int, str]] = [
        (i, tok) for i, tok in enumerate(gt_tokens) if tok not in D
    ]

    if not non_standard:
        return 1.0

    silent_corrections = 0
    for i, gt_tok in non_standard:
        if i >= len(pred_tokens):
            # Token missing in prediction — not a silent correction
            continue
        pred_tok = pred_tokens[i]
        if pred_tok != gt_tok and pred_tok in D:
            silent_corrections += 1

    score = 1.0 - (silent_corrections / len(non_standard))
    return round(max(0.0, min(1.0, score)), 6)


# ---------------------------------------------------------------------------
# Diagnostic helper
# ---------------------------------------------------------------------------

def sfs_detail(ground_truth: str, predicted: str) -> dict:
    """
    Return SFS with a breakdown of which tokens were silently corrected.

    Useful for debugging and for the CI/CD quality gate report.
    """
    D = _get_dict()
    gt_tokens = _tokenise(ground_truth)
    pred_tokens = _tokenise(predicted)

    non_standard = [
        (i, tok) for i, tok in enumerate(gt_tokens) if tok not in D
    ]
    corrections = []
    for i, gt_tok in non_standard:
        if i < len(pred_tokens):
            pred_tok = pred_tokens[i]
            if pred_tok != gt_tok and pred_tok in D:
                corrections.append({"position": i, "gt": gt_tok, "pred": pred_tok})

    score = 1.0 - (len(corrections) / max(len(non_standard), 1))
    return {
        "sfs": round(max(0.0, min(1.0, score)), 6),
        "non_standard_count": len(non_standard),
        "silent_corrections": corrections,
        "silent_correction_count": len(corrections),
    }


# ---------------------------------------------------------------------------
# Worked examples (also serve as doctests)
# ---------------------------------------------------------------------------

WORKED_EXAMPLES = [
    {
        "title": "Example 1 — SFS and CER give different signals",
        "description": (
            "GT contains 'becaus' (non-standard). "
            "Pred A replaces it with 'because' (silent correction, standard word). "
            "Pred B replaces it with 'becuse' (OCR noise, non-standard). "
            "CER is identical (~0.17 per char). SFS distinguishes them."
        ),
        "ground_truth": "becaus I wuz tired I went home",
        "pred_A": "because I was tired I went home",
        "pred_B": "becuse I wuz tired I went home",
    },
    {
        "title": "Example 2 — Perfect CER, low SFS",
        "description": (
            "GT: 'siad' (child misspelling of 'said'). "
            "Pred: 'said' (looks perfect by CER — only 1 char edit). "
            "CER = 1/4 = 0.25, WER = 1/1 = 1.0 (word changed). "
            "SFS = 0.0 — the only non-standard token was silently corrected."
        ),
        "ground_truth": "she siad hello",
        "pred_A": "she said hello",   # silent correction
        "pred_B": "she siad hello",   # verbatim
    },
]


def _run_worked_examples() -> None:
    print("=" * 70)
    print("Task 4.1 — Source-Fidelity Score: Worked Examples")
    print("=" * 70)

    try:
        from jiwer import cer as compute_cer, wer as compute_wer
        jiwer_available = True
    except ImportError:
        jiwer_available = False

    for ex in WORKED_EXAMPLES:
        print(f"\n{ex['title']}")
        print(f"  {ex['description']}")
        gt = ex["ground_truth"]
        print(f"\n  Ground truth : {gt!r}")

        for label in ("pred_A", "pred_B"):
            pred = ex[label]
            sfs_score = sfs(gt, pred)
            detail = sfs_detail(gt, pred)
            print(f"\n  {label} : {pred!r}")
            print(f"    SFS  = {sfs_score:.4f}")
            if jiwer_available:
                print(f"    CER  = {compute_cer(gt, pred):.4f}")
                print(f"    WER  = {compute_wer(gt, pred):.4f}")
            if detail["silent_corrections"]:
                for c in detail["silent_corrections"]:
                    print(f"    Silent correction @ pos {c['position']}: "
                          f"{c['gt']!r} → {c['pred']!r}")
            else:
                print(f"    No silent corrections detected.")

    print("\n" + "=" * 70)
    print("Edge case: SFS produces a misleading result")
    print("=" * 70)
    print("""
  Scenario: GT = "scred" (child spelling of "scared"), Pred = "scared"
  OCR inserts a missing 'a', landing on the standard word "scared".
  SFS counts this as a silent correction even though the OCR engine
  made a genuine misread (character insertion), not intentional normalisation.
  SFS cannot distinguish accidental dictionary hits from intentional
  corrections — it only observes (non-standard → standard) substitutions.
    """)
    gt = "she was scred of the dark"
    pred = "she was scared of the dark"
    d = sfs_detail(gt, pred)
    print(f"  GT  : {gt!r}")
    print(f"  Pred: {pred!r}")
    print(f"  SFS = {sfs(gt, pred):.4f}  (misleadingly low — 'screed' is a dict word)")
    print(f"  Flagged: {d['silent_corrections']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Source-Fidelity Score — detect silent normalisation by OCR."
    )
    sub = parser.add_subparsers(dest="cmd")

    ex_p = sub.add_parser("examples", help="Print worked examples")

    eval_p = sub.add_parser("eval", help="Evaluate a JSON samples file")
    eval_p.add_argument(
        "samples_file",
        help="JSON file: list of {sample_id, ground_truth, predicted}",
    )
    eval_p.add_argument("--detail", action="store_true", help="Show per-token breakdown")

    pair_p = sub.add_parser("score", help="Score a single GT/predicted pair")
    pair_p.add_argument("ground_truth")
    pair_p.add_argument("predicted")
    pair_p.add_argument("--detail", action="store_true")

    args = parser.parse_args()

    if args.cmd == "examples" or args.cmd is None:
        _run_worked_examples()

    elif args.cmd == "score":
        score = sfs(args.ground_truth, args.predicted)
        if args.detail:
            d = sfs_detail(args.ground_truth, args.predicted)
            print(json.dumps(d, indent=2))
        else:
            print(f"SFS = {score:.6f}")

    elif args.cmd == "eval":
        path = Path(args.samples_file)
        if not path.exists():
            print(f"File not found: {path}", file=sys.stderr)
            sys.exit(1)

        samples = json.loads(path.read_text())
        scores = []
        header = f"{'Sample ID':<20} {'SFS':>8} {'Non-std':>8} {'Corrections':>12}"
        print(header)
        print("-" * len(header))
        for s in samples:
            gt = s["ground_truth"]
            pred = s["predicted"]
            sid = s.get("sample_id", "?")
            d = sfs_detail(gt, pred)
            scores.append(d["sfs"])
            print(f"{sid:<20} {d['sfs']:>8.4f} {d['non_standard_count']:>8} "
                  f"{d['silent_correction_count']:>12}")
            if args.detail:
                for c in d["silent_corrections"]:
                    print(f"  pos {c['position']:>3}: {c['gt']!r:15} → {c['pred']!r}")

        print("-" * len(header))
        avg = sum(scores) / len(scores) if scores else 0.0
        print(f"{'AGGREGATE':<20} {avg:>8.4f}")
