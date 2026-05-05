"""Evaluation metrics for OCR output."""

from typing import List, Dict, Tuple
import json
from pathlib import Path
import logging

from jiwer import cer, wer
from utils.types import EvaluationMetrics

logger = logging.getLogger(__name__)


def _load_english_dictionary():
    """Load English word list for SFS computation."""
    dict_paths = ["/usr/share/dict/words", "/usr/share/dict/american-english"]
    for path in dict_paths:
        try:
            with open(path) as f:
                return set(w.strip().lower() for w in f if w.strip().isalpha())
        except OSError:
            continue
    # Minimal fallback — top ~200 most common English words
    return {
        'the','be','to','of','and','a','in','that','have','it','for','not',
        'on','with','he','as','you','do','at','this','but','his','by','from',
        'they','we','say','her','she','or','an','will','my','one','all','would',
        'there','their','what','so','up','out','if','about','who','get','which',
        'go','me','when','make','can','like','time','no','just','him','know',
        'take','people','into','year','your','good','some','could','them','see',
        'other','than','then','now','look','only','come','its','over','think',
        'also','back','after','use','two','how','our','work','first','well',
        'way','even','new','want','because','any','these','give','day','most','us'
    }

_ENGLISH_DICT = None

def _get_dict():
    global _ENGLISH_DICT
    if _ENGLISH_DICT is None:
        _ENGLISH_DICT = _load_english_dictionary()
    return _ENGLISH_DICT


class OCREvaluator:
    """Computes OCR evaluation metrics."""
    
    @staticmethod
    def compute_cer(ground_truth: str, predicted: str) -> float:
        """
        Compute Character Error Rate.
        
        Args:
            ground_truth: Reference text
            predicted: OCR output text
            
        Returns:
            CER score (0.0 = perfect, higher = worse)
        """
        if not ground_truth:
            return 1.0 if predicted else 0.0
        return cer(ground_truth, predicted)
    
    @staticmethod
    def compute_wer(ground_truth: str, predicted: str) -> float:
        """
        Compute Word Error Rate.
        
        Args:
            ground_truth: Reference text
            predicted: OCR output text
            
        Returns:
            WER score (0.0 = perfect, higher = worse)
        """
        if not ground_truth:
            return 1.0 if predicted else 0.0
        return wer(ground_truth, predicted)
    
    @staticmethod
    def compute_sentence_f1(ground_truth: str, predicted: str, 
                           overlap_threshold: float = 0.5) -> float:
        """
        Compute sentence-level F1 score based on word overlap.
        
        Segments text into sentences, then measures overlap between sets of sentences.
        
        Args:
            ground_truth: Reference text
            predicted: OCR output text
            overlap_threshold: Minimum Jaccard similarity (0.5 = 50%)
            
        Returns:
            F1 score (0.0 = perfect, 1.0 = worst)
        """
        # Simple sentence splitting by punctuation
        gt_sentences = [s.strip() for s in ground_truth.split('.') if s.strip()]
        pred_sentences = [s.strip() for s in predicted.split('.') if s.strip()]
        
        if not gt_sentences and not pred_sentences:
            return 1.0
        if not gt_sentences or not pred_sentences:
            return 0.0
        
        # Convert to word sets
        gt_sets = [set(s.lower().split()) for s in gt_sentences]
        pred_sets = [set(s.lower().split()) for s in pred_sentences]
        
        # Find matches using Jaccard similarity
        matched_gt = set()
        matched_pred = set()
        
        for i, gt_set in enumerate(gt_sets):
            for j, pred_set in enumerate(pred_sets):
                if i in matched_gt or j in matched_pred:
                    continue
                
                # Compute Jaccard similarity
                union = len(gt_set | pred_set)
                intersection = len(gt_set & pred_set)
                
                if union > 0:
                    jaccard = intersection / union
                    if jaccard >= overlap_threshold:
                        matched_gt.add(i)
                        matched_pred.add(j)
                        break
        
        # Compute precision, recall, F1
        precision = len(matched_pred) / len(pred_sets) if pred_sets else 0.0
        recall = len(matched_gt) / len(gt_sets) if gt_sets else 0.0
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    @staticmethod
    def compute_composite_score(cer_score: float, wer_score: float, f1_score: float,
                               weights: Tuple[float, float, float] = (0.3, 0.3, 0.4)) -> float:
        """
        Compute weighted composite score.
        
        Formula: weights[0] * (1 - CER) + weights[1] * (1 - WER) + weights[2] * F1
        
        Args:
            cer_score: Character Error Rate
            wer_score: Word Error Rate
            f1_score: Sentence F1 score
            weights: Tuple of (weight_cer, weight_wer, weight_f1)
            
        Returns:
            Composite score (0.0 = worst, 1.0 = best)
        """
        w_cer, w_wer, w_f1 = weights
        return (w_cer * (1 - cer_score) + 
                w_wer * (1 - wer_score) + 
                w_f1 * f1_score)
    
    @staticmethod
    def compute_source_fidelity_score(ground_truth: str, predicted: str) -> float:
        """
        Compute Source-Fidelity Score (SFS).

        Measures non-standard form preservation.
        SFS = 1 - (count of normalized tokens / total non-standard tokens)

        Args:
            ground_truth: Original text (with non-standard forms)
            predicted: OCR output

        Returns:
            SFS score (0.0 = all normalized, 1.0 = all preserved)
        """
        gt_words = ground_truth.lower().split()
        pred_words = predicted.lower().split()

        if not gt_words:
            return 1.0

        common_words = _get_dict()

        # Detect non-standard forms in ground truth
        non_standard_count = 0
        normalized_count = 0

        for i, gt_word in enumerate(gt_words):
            if gt_word not in common_words and len(gt_word) > 1:
                non_standard_count += 1

                # Check if it was changed in predicted
                if i < len(pred_words):
                    pred_word = pred_words[i]
                    # Simple check: if it's in common words, it was likely normalized
                    if pred_word in common_words and pred_word != gt_word:
                        normalized_count += 1

        if non_standard_count == 0:
            return 1.0

        sfs = 1 - (normalized_count / non_standard_count)
        return max(0.0, min(1.0, sfs))
    
    def evaluate_sample(self, ground_truth: str, predicted: str, 
                       sample_id: str) -> EvaluationMetrics:
        """
        Evaluate a single sample and return all metrics.
        
        Args:
            ground_truth: Reference text
            predicted: OCR output
            sample_id: Sample identifier
            
        Returns:
            EvaluationMetrics object
        """
        cer_score = self.compute_cer(ground_truth, predicted)
        wer_score = self.compute_wer(ground_truth, predicted)
        f1_score = self.compute_sentence_f1(ground_truth, predicted)
        composite = self.compute_composite_score(cer_score, wer_score, f1_score)
        
        return EvaluationMetrics(
            cer=cer_score,
            wer=wer_score,
            sentence_f1=f1_score,
            composite_score=composite,
            sample_id=sample_id,
            ground_truth=ground_truth,
            predicted=predicted
        )
    
    def evaluate_batch(self, samples: List[Dict[str, str]]) -> List[EvaluationMetrics]:
        """
        Evaluate a batch of samples.
        
        Args:
            samples: List of dicts with 'sample_id', 'ground_truth', 'predicted'
            
        Returns:
            List of EvaluationMetrics
        """
        results = []
        for sample in samples:
            metrics = self.evaluate_sample(
                ground_truth=sample['ground_truth'],
                predicted=sample['predicted'],
                sample_id=sample.get('sample_id', 'unknown')
            )
            results.append(metrics)
        
        return results
    
    def generate_report(self, metrics_list: List[EvaluationMetrics], 
                       output_path: Path = None) -> Dict:
        """
        Generate evaluation report from metrics.
        
        Args:
            metrics_list: List of evaluation metrics
            output_path: Optional path to save JSON report
            
        Returns:
            Report dictionary
        """
        if not metrics_list:
            return {}
        
        # Aggregate metrics
        avg_cer = sum(m.cer for m in metrics_list) / len(metrics_list)
        avg_wer = sum(m.wer for m in metrics_list) / len(metrics_list)
        avg_f1 = sum(m.sentence_f1 for m in metrics_list) / len(metrics_list)
        avg_composite = sum(m.composite_score for m in metrics_list) / len(metrics_list)
        
        report = {
            'num_samples': len(metrics_list),
            'metrics': {
                'cer_avg': avg_cer,
                'wer_avg': avg_wer,
                'sentence_f1_avg': avg_f1,
                'composite_score_avg': avg_composite
            },
            'samples': [
                {
                    'sample_id': m.sample_id,
                    'cer': m.cer,
                    'wer': m.wer,
                    'sentence_f1': m.sentence_f1,
                    'composite_score': m.composite_score
                }
                for m in metrics_list
            ]
        }
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Report saved to {output_path}")
        
        return report


def eval_simple(ground_truth: str, predicted: str, sample_id: str = 'default') -> Dict:
    """
    Standalone function to evaluate OCR output.
    
    Args:
        ground_truth: Reference text
        predicted: OCR output
        sample_id: Sample identifier
        
    Returns:
        Dictionary with all metrics
    """
    evaluator = OCREvaluator()
    metrics = evaluator.evaluate_sample(ground_truth, predicted, sample_id)
    
    return {
        'sample_id': metrics.sample_id,
        'cer': metrics.cer,
        'wer': metrics.wer,
        'sentence_f1': metrics.sentence_f1,
        'composite_score': metrics.composite_score
    }


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Evaluate OCR output against ground-truth transcriptions."
    )
    parser.add_argument(
        "samples_file",
        help="JSON file with list of {sample_id, ground_truth, predicted} objects",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Optional path to save JSON report",
    )
    args = parser.parse_args()

    samples_path = Path(args.samples_file)
    if not samples_path.exists():
        print(f"Error: file not found: {samples_path}", file=sys.stderr)
        sys.exit(1)

    samples = json.loads(samples_path.read_text())
    evaluator = OCREvaluator()
    metrics_list = evaluator.evaluate_batch(samples)
    output_path = Path(args.output) if args.output else None
    report = evaluator.generate_report(metrics_list, output_path)

    # Per-sample table
    header = f"{'Sample ID':<20} {'CER':>8} {'WER':>8} {'F1':>8} {'Composite':>10}"
    print(header)
    print("-" * len(header))
    for m in metrics_list:
        print(f"{m.sample_id:<20} {m.cer:>8.4f} {m.wer:>8.4f} {m.sentence_f1:>8.4f} {m.composite_score:>10.4f}")

    # Aggregate
    print("-" * len(header))
    agg = report["metrics"]
    print(f"{'AGGREGATE':<20} {agg['cer_avg']:>8.4f} {agg['wer_avg']:>8.4f} {agg['sentence_f1_avg']:>8.4f} {agg['composite_score_avg']:>10.4f}")

    if output_path:
        print(f"\nReport saved to {output_path}")
