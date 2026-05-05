"""Core types and data structures for the pipeline."""

from dataclasses import dataclass
from typing import Optional, List


@dataclass
class OCRResult:
    """Result from OCR processing."""
    text: str
    confidence: float
    bounding_box: Optional[List[float]] = None
    

@dataclass
class SentenceResult:
    """Result from sentence segmentation."""
    text: str
    source_sentences: int  # Number of OCR results that contributed
    confidence: float
    

@dataclass
class ClassifierResult:
    """Result from sentence classifier."""
    text: str
    label: str  # Simple, Compound, Complex, Compound-Complex, Incomplete
    confidence: float
    reasoning: str
    agent_path: List[str]
    

@dataclass
class FinalResult:
    """Final result after all processing."""
    original_text: str
    final_label: str
    confidence: float
    embedded_found: bool = False
    embedded_text: Optional[str] = None
    embedded_label: Optional[str] = None
    agent_path: Optional[List[str]] = None


@dataclass
class EvaluationMetrics:
    """Evaluation metrics for OCR output."""
    cer: float  # Character Error Rate
    wer: float  # Word Error Rate
    sentence_f1: float  # Sentence-level F1
    composite_score: float  # Weighted composite
    sample_id: str
    ground_truth: str
    predicted: str
