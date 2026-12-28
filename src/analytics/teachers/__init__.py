"""Phase 14: Teacher Analytics and Adjusted Teacher Effectiveness Module.
Provides teacher profile analytics, workload modeling, starting-level adjusted effectiveness,
multi-year stability metrics, turnover rates, and school workforce aggregates.
"""

from pathlib import Path

ANALYTICS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYTICS_DIR.parent.parent.parent
DATA_PROCESSED_TEACHER = PROJECT_ROOT / "data" / "processed" / "teacher_analytics"
REPORTS_FIGURES_TEACHER = PROJECT_ROOT / "reports" / "figures" / "teacher_analytics"

__all__ = [
    "PROJECT_ROOT",
    "DATA_PROCESSED_TEACHER",
    "REPORTS_FIGURES_TEACHER",
]
