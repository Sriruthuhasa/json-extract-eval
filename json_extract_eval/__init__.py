"""json-extract-eval: field-level precision / recall / F1 for LLM JSON extraction."""
from .core import Counts, Options, RecordResult, Report, evaluate, score_record

__all__ = ["Counts", "Options", "RecordResult", "Report", "evaluate", "score_record"]
__version__ = "0.1.0"
