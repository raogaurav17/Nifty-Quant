"""Cross-sectional alpha signal analysis package."""

from nifty_quant.domain.signals.analyzer import DEFAULT_HORIZONS, SignalAnalyzer
from nifty_quant.domain.signals.models import (
    HorizonICStats,
    QuintileBucket,
    SignalComparisonResult,
    SignalDiagnostics,
)

__all__ = [
    "DEFAULT_HORIZONS",
    "HorizonICStats",
    "QuintileBucket",
    "SignalAnalyzer",
    "SignalComparisonResult",
    "SignalDiagnostics",
]
