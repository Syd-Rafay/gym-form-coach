"""Recording package for angle data collection and offline filtering."""

from .filter import (
    DEFAULT_CUTOFF_HZ,
    DEFAULT_ORDER,
    DEFAULT_SAMPLE_RATE_HZ,
    apply_filter_to_series,
    design_butter_lowpass,
    filter_csv,
)
from .recorder import AngleRecorder

__all__ = [
    "AngleRecorder",
    "apply_filter_to_series",
    "design_butter_lowpass",
    "filter_csv",
    "DEFAULT_CUTOFF_HZ",
    "DEFAULT_ORDER",
    "DEFAULT_SAMPLE_RATE_HZ",
]
